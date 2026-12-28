#include "llama-mmap.h"

#include "llama-impl.h"

#include "ggml.h"

#include <cstring>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <cerrno>
#include <algorithm>

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #include <fcntl.h>
        #include <sys/stat.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
        #if defined(_POSIX_MEMLOCK_RANGE)
            #include <sys/resource.h>
        #endif
    #endif
#endif

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <malloc.h>
    #include <windows.h>
    #include <io.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#ifdef _WIN32
#    define llama_mmap_ftell _ftelli64
#    define llama_mmap_fseek _fseeki64
#else
#    define llama_mmap_ftell ftello
#    define llama_mmap_fseek fseeko
#endif

// TODO: consider moving to llama-impl.h if needed in more places
#if defined(_WIN32)
static std::string llama_format_win_err(DWORD err) {
    LPSTR buf;
    size_t size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 NULL, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&buf, 0, NULL);
    if (!size) {
        return "FormatMessageA failed";
    }
    std::string ret(buf, size);
    LocalFree(buf);
    return ret;
}
#endif

// llama_file

struct llama_file::impl {
#if defined(_WIN32)
    // Keep the buffered handle as the logical cursor; the direct handle only issues aligned I/O.
    HANDLE fp_win32        = INVALID_HANDLE_VALUE;
    HANDLE fp_win32_direct = INVALID_HANDLE_VALUE;

    std::string GetErrorMessageWin32(DWORD error_code) const {
        std::string ret;
        LPSTR lpMsgBuf = NULL;
        DWORD bufLen = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                    NULL, error_code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&lpMsgBuf, 0, NULL);
        if (!bufLen) {
            ret = format("Win32 error code: %lx", error_code);
        } else {
            ret = lpMsgBuf;
            LocalFree(lpMsgBuf);
        }

        while (!ret.empty() && (ret.back() == '\r' || ret.back() == '\n')) {
            ret.pop_back();
        }

        return ret;
    }

    impl(const char * fname, const char * mode, const bool use_direct_io = false) : fname(fname) {
        init_buffered_io(mode);
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            DWORD error = ERROR_SUCCESS;
            if (!init_direct_io(error)) {
                LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                               fname, GetErrorMessageWin32(error).c_str());
            }
        }
    }

    bool init_direct_io(DWORD& error) {
        error = ERROR_SUCCESS;
        alignment = 1;

        fp_win32_direct = ReOpenFile(
            fp_win32,
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_FLAG_NO_BUFFERING);

        if (fp_win32_direct == INVALID_HANDLE_VALUE) {
            error = GetLastError();
            return false;
        }

        const bool ok = [&]() -> bool {
#if defined(NTDDI_VERSION) && defined(NTDDI_WIN8) && (NTDDI_VERSION >= NTDDI_WIN8)
            FILE_STORAGE_INFO storage_info{};
            if (!GetFileInformationByHandleEx(
                    fp_win32_direct,
                    FileStorageInfo,
                    &storage_info,
                    static_cast<DWORD>(sizeof(storage_info)))) {
                error = GetLastError();
                return false;
            }

            alignment = std::max<size_t>({
                static_cast<size_t>(storage_info.LogicalBytesPerSector),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForAtomicity),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForPerformance),
                static_cast<size_t>(storage_info.FileSystemEffectivePhysicalBytesPerSectorForAtomicity)
            });
#else
            error = ERROR_NOT_SUPPORTED;
            return false;
#endif
            // Required for bit-mask rounding and aligned allocation schemes.
            if (alignment <= 1 || (alignment & (alignment - 1)) != 0) {
                error = ERROR_NOT_SUPPORTED;
                return false;
            }

            // ReOpenFile creates a distinct handle; explicitly start direct I/O at offset 0.
            LARGE_INTEGER zero{};
            if (!SetFilePointerEx(fp_win32_direct, zero, nullptr, FILE_BEGIN)) {
                error = GetLastError();
                return false;
            }

            return true;
        }();

        if (!ok) {
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            return false;
        }

        LLAMA_LOG_INFO("%s: file '%s' opened with unbuffered I/O (alignment: %zu bytes)\n",
                       __func__, fname.c_str(), alignment);
        return true;
    }

    void init_buffered_io(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        LARGE_INTEGER li;
        li.QuadPart = 0;
        BOOL ret = SetFilePointerEx(fp_win32, li, &li, FILE_CURRENT);
        if (!ret) {
            throw std::runtime_error(format("tell error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        return li.QuadPart;
    }

    void seek(size_t offset, int whence) const {
        static_assert(SEEK_SET == FILE_BEGIN, "SEEK_SET != FILE_BEGIN");
        static_assert(SEEK_CUR == FILE_CURRENT, "SEEK_CUR != FILE_CURRENT");
        static_assert(SEEK_END == FILE_END, "SEEK_END != FILE_END");

        LARGE_INTEGER li;
        li.QuadPart = offset;
        BOOL ret = SetFilePointerEx(fp_win32, li, NULL, whence);
        if (!ret) {
            throw std::runtime_error(format("seek error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t read_offset = tell();
        if (read_offset > size) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (!has_direct_io()) {
            const size_t read_size = std::min(len, size - read_offset);
            size_t bytes_read = 0;
            while (bytes_read < read_size) {
                const DWORD to_read = (DWORD) std::min<size_t>(read_size - bytes_read, MAXDWORD);
                DWORD chunk_read = 0;
                BOOL result = ReadFile(fp_win32, reinterpret_cast<char *>(ptr) + bytes_read,
                                       to_read, &chunk_read, NULL);
                if (!result) {
                    throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
                }
                if (chunk_read < to_read) {
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += chunk_read;
            }
            return;
        }

        DWORD error = ERROR_SUCCESS;
        if ((read_offset & (alignment - 1)) != 0 ||
            (len & (alignment - 1)) != 0 ||
            (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) != 0) {
            error = ERROR_INVALID_PARAMETER;
        } else {
            LARGE_INTEGER li;
            li.QuadPart = read_offset;
            if (!SetFilePointerEx(fp_win32_direct, li, NULL, FILE_BEGIN)) {
                error = GetLastError();
            }
        }

        size_t bytes_read = 0;
        const size_t max_read_size = (size_t) MAXDWORD & ~(alignment - 1);
        while (error == ERROR_SUCCESS && bytes_read < len) {
            const DWORD to_read = (DWORD) std::min(len - bytes_read, max_read_size);
            DWORD chunk_read = 0;
            BOOL result = ReadFile(fp_win32_direct, reinterpret_cast<char *>(ptr) + bytes_read,
                                   to_read, &chunk_read, NULL);
            if (!result) {
                error = GetLastError();
                if (error == ERROR_HANDLE_EOF && bytes_read == size - read_offset) {
                    error = ERROR_SUCCESS;
                    break;
                }
                break;
            }

            bytes_read += chunk_read;
            if (chunk_read < to_read) {
                if (bytes_read == size - read_offset) {
                    break;
                }
                error = ERROR_HANDLE_EOF;
            }
        }

        if (error == ERROR_INVALID_PARAMETER || error == ERROR_INVALID_USER_BUFFER || error == ERROR_NOACCESS) {
            LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                           __func__, fname.c_str(), GetErrorMessageWin32(error).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(read_offset, SEEK_SET);
            read_raw_unsafe(ptr, len);
            return;
        }
        if (error != ERROR_SUCCESS) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(error).c_str()));
        }

        seek(len > size - read_offset ? size : read_offset + len, SEEK_SET);
    }

    void read_aligned_chunk(void * dest, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        const size_t aligned_offset = offset & ~(alignment - 1);
        const size_t offset_from_alignment = offset - aligned_offset;
        const size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);
        const size_t buffer_size = std::min<size_t>(bytes_to_read, LLAMA_DIRECT_IO_BUFFER_SIZE);

        struct aligned_buffer_deleter {
            void operator()(void * p) const { _aligned_free(p); }
        };
        std::unique_ptr<void, aligned_buffer_deleter> buffer(_aligned_malloc(buffer_size, alignment));
        if (!buffer) {
            LLAMA_LOG_WARN("%s: Falling back to buffered I/O due to %s\n",
                           __func__, GetErrorMessageWin32(ERROR_NOT_ENOUGH_MEMORY).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(buffer.get(), n);

            const size_t chunk_skip = std::min(skip, n);
            const size_t count = std::min(n - chunk_skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(buffer.get()) + chunk_skip, count);

            copied += count;
            skip   -= chunk_skip;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t val;
        read_raw(&val, sizeof(val));
        return val;
    }

    void write_raw(const void * ptr, size_t len) const {
        size_t bytes_written = 0;
        while (bytes_written < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_written, LLAMA_DIRECT_IO_BUFFER_SIZE);
            DWORD chunk_written = 0;
            BOOL result = WriteFile(fp_win32, reinterpret_cast<char const*>(ptr) + bytes_written, chunk_size, &chunk_written, NULL);
            if (!result) {
                throw std::runtime_error(format("write error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_written < chunk_size || chunk_written == 0) {
                throw std::runtime_error("unexpectedly failed to write bytes");
            }

            bytes_written += chunk_written;
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fp_win32_direct != INVALID_HANDLE_VALUE && alignment > 1;
    }

    ~impl() {
        if (fp_win32_direct != INVALID_HANDLE_VALUE) {
            CloseHandle(fp_win32_direct);
        }
        if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    std::string fname;
#else
    impl(const char * fname, const char * mode, [[maybe_unused]] const bool use_direct_io = false) : fname(fname) {
#ifdef __linux__
        // Try unbuffered I/O for read only
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            if (init_fd()) {
                LLAMA_LOG_INFO("%s: file '%s' opened with direct I/O (alignment: %zu bytes)\n",
                               __func__, fname, alignment);
                return;
            }
            LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                           fname, strerror(errno));
        }
#endif
        init_fp(mode);
    }

#ifdef __linux__
    bool init_fd() {
        fd = open(fname.c_str(), O_RDONLY | O_DIRECT);

        if (fd != -1) {
            struct stat file_stats{};
            fstat(fd, &file_stats);

            size = file_stats.st_size;
            alignment = file_stats.st_blksize;

            off_t ret = lseek(fd, 0, SEEK_SET);
            if (ret == -1) {
                throw std::runtime_error(format("seek error: %s", strerror(errno)));
            }
            return true;
        }
        return false;
    }
#endif

    void init_fp(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        if (fd == -1) {
            off_t ret = llama_mmap_ftell(fp);
            if (ret == -1) {
                throw std::runtime_error(format("ftell error: %s", strerror(errno)));
            }

            return (size_t) ret;
        }

        off_t pos = lseek(fd, 0, SEEK_CUR);
        if (pos == -1) {
            throw std::runtime_error(format("lseek error: %s", strerror(errno)));
        }
        return (size_t) pos;
    }

    void seek(size_t offset, int whence) const {
        off_t ret = 0;
        if (fd == -1) {
            ret = llama_mmap_fseek(fp, offset, whence);
        } else {
            ret = lseek(fd, offset, whence);
        }
        if (ret == -1) {
            throw std::runtime_error(format("seek error: %s", strerror(errno)));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        errno = 0;
        if (fd == -1) {
            const size_t read_offset = tell();
            const size_t to_read = std::min(len, size - read_offset);

            std::size_t ret = std::fread(ptr, to_read, 1, fp);
            if (ferror(fp)) {
                throw std::runtime_error(format("read error: %s", strerror(errno)));
            }
            if (to_read > 0 && ret != 1) {
                throw std::runtime_error("unexpectedly reached end of file");
            }
        } else {
            size_t bytes_read = 0;
            while (bytes_read < len) {
                const size_t to_read = len - bytes_read;
                ssize_t ret = ::read(fd, reinterpret_cast<char *>(ptr) + bytes_read, to_read);

                if (ret == -1) {
                    if (errno == EINTR) {
                        continue;
                    }
                    if (errno == EFAULT || errno == EINVAL || errno == EIO) {
                        LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                                       __func__, fname.c_str(), strerror(errno));
                        const size_t read_offset = tell();
                        close(fd);
                        fd = -1;
                        alignment = 1;
                        init_fp("rb");
                        seek(read_offset, SEEK_SET);
                        read_raw_unsafe(static_cast<char *>(ptr) + bytes_read, to_read);
                        return;
                    }
                    throw std::runtime_error(format("read error: %s", strerror(errno)));
                }
                if (ret == 0) {
                    off_t pos = lseek(fd, 0, SEEK_CUR);
                    if (pos != -1 && (size_t) pos == size) {
                        std::memset(reinterpret_cast<char *>(ptr) + bytes_read, 0, len - bytes_read);
                        return;
                    }
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += (size_t) ret;
            }
        }
    }

    void read_aligned_chunk(void * dest, size_t len) {
        size_t offset = tell();
        off_t aligned_offset = offset & ~(alignment - 1);
        off_t offset_from_alignment = offset - aligned_offset;
        size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);

        // stage through a bounded buffer, so that a large tensor is not held in memory twice while it loads
        const size_t buffer_size = std::min<size_t>(bytes_to_read, LLAMA_DIRECT_IO_BUFFER_SIZE);

        void * raw_buffer = nullptr;
        int ret = posix_memalign(&raw_buffer, alignment, buffer_size);
        if (ret != 0) {
            LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                           __func__, fname.c_str(), strerror(ret));
            close(fd);
            fd = -1;
            alignment = 1;
            init_fp("rb");
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        struct aligned_buffer_deleter {
            void operator()(void * p) const { free(p); }
        };
        std::unique_ptr<void, aligned_buffer_deleter> buffer(raw_buffer);

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(buffer.get(), n);

            const size_t count = std::min(n - skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(buffer.get()) + skip, count);

            copied += count;
            skip    = 0;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t ret;
        read_raw(&ret, sizeof(ret));
        return ret;
    }

    void write_raw(const void * ptr, size_t len) const {
        if (len == 0) {
            return;
        }
        errno = 0;
        size_t ret = std::fwrite(ptr, len, 1, fp);
        if (ret != 1) {
            throw std::runtime_error(format("write error: %s", strerror(errno)));
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fd != -1 && alignment > 1;
    }

    ~impl() {
        if (fd != -1) {
            close(fd);
        } else if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    int fd = -1;
    std::string fname;
#endif

    size_t read_alignment() const {
        return alignment;
    }

    size_t alignment = 1;

    FILE * fp{};
    size_t size{};
    bool owns_fp = true;
};

llama_file::llama_file(const char * fname, const char * mode, const bool use_direct_io) :
    pimpl(std::make_unique<impl>(fname, mode, use_direct_io)) {}

llama_file::llama_file(FILE * file) : pimpl(std::make_unique<impl>(file)) {}

llama_file::~llama_file() = default;

size_t llama_file::tell() const { return pimpl->tell(); }
size_t llama_file::size() const { return pimpl->size; }

size_t llama_file::read_alignment() const { return pimpl->read_alignment(); }
bool llama_file::has_direct_io() const { return pimpl->has_direct_io(); }

const char * llama_file::path() const { return pimpl->fname.c_str(); }

int llama_file::file_id() const {
#ifdef _WIN32
    return _fileno(pimpl->fp);
#else
    if (pimpl->fd != -1) {
        return pimpl->fd;
    }
#if defined(fileno)
    return fileno(pimpl->fp);
#else
    return ::fileno(pimpl->fp);
#endif
#endif
}

void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }
void llama_file::read_raw(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }
void llama_file::read_raw_unsafe(void * ptr, size_t len) { pimpl->read_raw_unsafe(ptr, len); }

uint32_t llama_file::read_u32() { return pimpl->read_u32(); }

void llama_file::write_raw(const void * ptr, size_t len) const { pimpl->write_raw(ptr, len); }
void llama_file::write_u32(uint32_t val) const { pimpl->write_u32(val); }

// llama_mmap

#if defined(_POSIX_MAPPED_FILES) || defined(_WIN32)
// merge `ranges` and return their complement within [0, limit)
static llama_mmap::ranges ranges_complement(llama_mmap::ranges ranges, size_t limit) {
    llama_mmap::ranges res;
    std::sort(ranges.begin(), ranges.end());

    size_t pos = 0;
    for (const auto & range : ranges) {
        const size_t beg = std::min(range.first,  limit);
        const size_t end = std::min(range.second, limit);
        if (beg > pos) {
            res.emplace_back(pos, beg);
        }
        pos = std::max(pos, end);
    }
    if (pos < limit) {
        res.emplace_back(pos, limit);
    }

    return res;
}
#endif

struct llama_mmap::impl {
#ifdef _POSIX_MAPPED_FILES
    std::vector<std::pair<size_t, size_t>> mapped_fragments;

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges,
            bool lazy_random) {
        size = file->size();
        int fd = file->file_id();
        int flags = MAP_SHARED;
        if (numa) { prefetch = 0; }
#ifdef __linux__
        if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) {
            LLAMA_LOG_WARN("warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                    strerror(errno));
        }
        // MAP_POPULATE would fault in the lazy ranges too
        if (prefetch && lazy_ranges.empty()) { flags |= MAP_POPULATE; }
#endif
        addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }

        // page-aligned madvise over [beg, end), clamped to the file
        auto advise = [&](size_t beg, size_t end, int advice, const char * name) {
            const size_t page_size = sysconf(_SC_PAGESIZE);
            beg = beg & ~(page_size - 1);
            end = std::min((end + page_size - 1) & ~(page_size - 1), file->size());
            if (beg >= end) {
                return;
            }
            if (posix_madvise((char *) addr + beg, end - beg, advice)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., %s) failed: %s\n", name, strerror(errno));
            }
        };

        if (prefetch > 0) {
            for (const auto & range : ranges_complement(lazy_ranges, std::min(file->size(), prefetch))) {
                advise(range.first, range.second, POSIX_MADV_WILLNEED, "POSIX_MADV_WILLNEED");
            }
        }
        if (lazy_random) {
            for (const auto & range : lazy_ranges) {
                advise(range.first, range.second, POSIX_MADV_RANDOM, "POSIX_MADV_RANDOM");
            }
        }
        if (numa) {
            if (posix_madvise(addr, file->size(), POSIX_MADV_RANDOM)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_RANDOM) failed: %s\n",
                        strerror(errno));
            }
        }

        mapped_fragments.emplace_back(0, file->size());
    }

    static void align_range(size_t * first, size_t * last, size_t page_size) {
        size_t offset_in_page = *first & (page_size - 1);
        size_t offset_to_page = offset_in_page == 0 ? 0 : page_size - offset_in_page;
        *first += offset_to_page;

        *last = *last & ~(page_size - 1);

        if (*last <= *first) {
            *last = *first;
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        int page_size = sysconf(_SC_PAGESIZE);
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        GGML_ASSERT(first % page_size == 0);
        GGML_ASSERT(last % page_size == 0);
        GGML_ASSERT(last > first);

        void * next_page_start = (uint8_t *) addr + first;

        if (munmap(next_page_start, len)) {
            LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
        }

        std::vector<std::pair<size_t, size_t>> new_mapped_fragments;
        for (const auto & frag : mapped_fragments) {
            if (frag.first < first && frag.second > last) {
                new_mapped_fragments.emplace_back(frag.first, first);
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first < first && frag.second > first) {
                new_mapped_fragments.emplace_back(frag.first, first);
            } else if (frag.first < last && frag.second > last) {
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first >= first && frag.second <= last) {
            } else {
                new_mapped_fragments.push_back(frag);
            }
        }
        mapped_fragments = std::move(new_mapped_fragments);
    }

    ~impl() {
        for (const auto & frag : mapped_fragments) {
            if (munmap((char *) addr + frag.first, frag.second - frag.first)) {
                LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
            }
        }
    }
#elif defined(_WIN32)
    HANDLE hMapping = nullptr;

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges,
            bool lazy_random) {
        GGML_UNUSED(numa);

        size = file->size();

        HANDLE hFile = (HANDLE) _get_osfhandle(file->file_id());

        hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);

        if (hMapping == NULL) {
            DWORD error = GetLastError();
            throw std::runtime_error(format("CreateFileMappingA failed: %s", llama_format_win_err(error).c_str()));
        }

        addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        DWORD error = GetLastError();

        if (addr == NULL) {
            CloseHandle(hMapping);
            throw std::runtime_error(format("MapViewOfFile failed: %s", llama_format_win_err(error).c_str()));
        }

        if (prefetch > 0) {
#if _WIN32_WINNT >= 0x602
            BOOL (WINAPI *pPrefetchVirtualMemory) (HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");

            pPrefetchVirtualMemory = (decltype(pPrefetchVirtualMemory))(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");

            if (pPrefetchVirtualMemory) {
                std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
                for (const auto & range : ranges_complement(lazy_ranges, std::min(size, prefetch))) {
                    WIN32_MEMORY_RANGE_ENTRY entry;
                    entry.VirtualAddress = (char *) addr + range.first;
                    entry.NumberOfBytes  = (SIZE_T) (range.second - range.first);
                    entries.push_back(entry);
                }
                if (!entries.empty() &&
                        !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
                    LLAMA_LOG_WARN("warning: PrefetchVirtualMemory failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
#else
            LLAMA_LOG_DEBUG("skipping PrefetchVirtualMemory because _WIN32_WINNT < 0x602\n");
#endif
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
    }

    ~impl() {
        if (hMapping) {
            if (addr) {
                if (!UnmapViewOfFile(addr)) {
                    LLAMA_LOG_WARN("warning: UnmapViewOfFile failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
            if (!CloseHandle(hMapping)) {
                LLAMA_LOG_WARN("warning: CloseHandle failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
            }
        }
    }
#else
    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges,
            bool lazy_random) {
        GGML_UNUSED(file);
        GGML_UNUSED(prefetch);
        GGML_UNUSED(numa);
        GGML_UNUSED(lazy_ranges);
        GGML_UNUSED(lazy_random);

        throw std::runtime_error("mmap not supported");
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }
#endif

    void * addr;
    size_t size;
};

llama_mmap::llama_mmap(struct llama_file * file, size_t prefetch, bool numa,
        const ranges & lazy_ranges, bool lazy_random) :
    pimpl(std::make_unique<impl>(file, prefetch, numa, lazy_ranges, lazy_random)) {}
llama_mmap::~llama_mmap() = default;

size_t llama_mmap::size() const { return pimpl->size; }
void * llama_mmap::addr() const { return pimpl->addr; }

void llama_mmap::unmap_fragment(size_t first, size_t last) { pimpl->unmap_fragment(first, last); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mmap::SUPPORTED  = true;
#else
const bool llama_mmap::SUPPORTED  = false;
#endif

// llama_mlock

struct llama_mlock::impl {
#ifdef _POSIX_MEMLOCK_RANGE
    static size_t lock_granularity() {
        return (size_t) sysconf(_SC_PAGESIZE);
    }

    bool raw_lock(const void * addr, size_t size) const {
        if (!mlock(addr, size)) {
            return true;
        }

#ifdef __APPLE__
#define MLOCK_SUGGESTION \
        "Try increasing the sysctl values 'vm.user_wire_limit' and 'vm.global_user_wire_limit' and/or " \
        "decreasing 'vm.global_no_user_wire_amount'.  Also try increasing RLIMIT_MEMLOCK (ulimit -l).\n"
#else
#define MLOCK_SUGGESTION \
        "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root).\n"
#endif

        char* errmsg = std::strerror(errno);
        bool suggest = (errno == ENOMEM);
#if defined(TARGET_OS_VISION) || defined(TARGET_OS_TV) || defined(_AIX) || defined(__HAIKU__)
        // visionOS/tvOS/Haiku don't support RLIMIT_MEMLOCK
        // Skip resource limit checks on these platforms
        suggest = false;
#else
        struct rlimit lock_limit;
        if (suggest && getrlimit(RLIMIT_MEMLOCK, &lock_limit)) {
            suggest = false;
        }
        if (suggest && ((uint64_t)lock_limit.rlim_max > (uint64_t)lock_limit.rlim_cur + size)) {
            suggest = false;
        }
#endif

        LLAMA_LOG_WARN("warning: failed to mlock %zu-byte buffer (after previously locking %zu bytes): %s\n%s",
                size, this->size, errmsg, suggest ? MLOCK_SUGGESTION : "");
        return false;
    }

    static void raw_unlock(void * addr, size_t size) {
        if (munlock(addr, size)) {
            LLAMA_LOG_WARN("warning: failed to munlock buffer: %s\n", std::strerror(errno));
        }
    }
#elif defined(_WIN32)
    static size_t lock_granularity() {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }

    bool raw_lock(void * ptr, size_t len) const {
        for (int tries = 1; ; tries++) {
            if (VirtualLock(ptr, len)) {
                return true;
            }
            if (tries == 2) {
                LLAMA_LOG_WARN("warning: failed to VirtualLock %zu-byte buffer (after previously locking %zu bytes): %s\n",
                    len, size, llama_format_win_err(GetLastError()).c_str());
                return false;
            }

            SIZE_T min_ws_size, max_ws_size;
            if (!GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws_size, &max_ws_size)) {
                LLAMA_LOG_WARN("warning: GetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
            size_t increment = len + 1048576;
            min_ws_size += increment;
            max_ws_size += increment;
            if (!SetProcessWorkingSetSize(GetCurrentProcess(), min_ws_size, max_ws_size)) {
                LLAMA_LOG_WARN("warning: SetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
        }
    }

    static void raw_unlock(void * ptr, size_t len) {
        if (!VirtualUnlock(ptr, len)) {
            LLAMA_LOG_WARN("warning: failed to VirtualUnlock buffer: %s\n",
                    llama_format_win_err(GetLastError()).c_str());
        }
    }
#else
    static size_t lock_granularity() {
        return (size_t) 65536;
    }

    bool raw_lock(const void * addr, size_t len) const {
        LLAMA_LOG_WARN("warning: mlock not supported on this system\n");
        return false;
    }

    static void raw_unlock(const void * addr, size_t len) {}
#endif

    impl() : addr(NULL), size(0), failed_already(false) {}

    void init(void * ptr) {
        GGML_ASSERT(addr == NULL && size == 0);
        addr = ptr;
    }

    void grow_to(size_t target_size) {
        GGML_ASSERT(addr);
        if (failed_already) {
            return;
        }
        size_t granularity = lock_granularity();
        target_size = (target_size + granularity - 1) & ~(granularity - 1);
        if (target_size > size) {
            if (raw_lock((uint8_t *) addr + size, target_size - size)) {
                size = target_size;
            } else {
                failed_already = true;
            }
        }
    }

    void * addr;
    size_t size;

    bool failed_already;
};

llama_mlock::llama_mlock() : pimpl(std::make_unique<impl>()) {}
llama_mlock::~llama_mlock() = default;

void llama_mlock::init(void * ptr) { pimpl->init(ptr); }
void llama_mlock::grow_to(size_t target_size) { pimpl->grow_to(target_size); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mlock::SUPPORTED = true;
#else
const bool llama_mlock::SUPPORTED = false;
#endif

void llama_prefetch(llama_memory_ranges mr) {
#if defined(__linux__) || defined(__APPLE__) || (defined(_WIN32) && _WIN32_WINNT >= 0x602)
    if (mr.empty()) {
        return;
    }

#if defined(_WIN32)
    using prefetch_virtual_memory_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const auto pPrefetchVirtualMemory = (prefetch_virtual_memory_t) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (!pPrefetchVirtualMemory) {
        return;
    }

    static const long page_size = [] {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return (long) info.dwPageSize;
    }();
#else
    static const long page_size = sysconf(_SC_PAGESIZE);
#endif
    if (page_size <= 0) {
        return;
    }

    const size_t page = (size_t) page_size;
    std::sort(mr.begin(), mr.end(), [](const llama_memory_range & a, const llama_memory_range & b) {
        return (uintptr_t) a.addr < (uintptr_t) b.addr;
    });

    uintptr_t begin = 0, end = 0;
    size_t n_ranges = 0;
    for (const auto & range : mr) {
        if (!range.addr || range.size == 0) {
            continue;
        }
        const uintptr_t pointer = (uintptr_t) range.addr;
        const uintptr_t first = pointer / page * page;
        const uintptr_t last = (pointer + range.size + page - 1) / page * page;
        if (end && first > end) {
            mr[n_ranges++] = { (const void *) begin, end - begin };
            end = 0;
        }
        if (!end) {
            begin = first;
        }
        end = std::max(end, last);
    }
    if (end) {
        mr[n_ranges++] = { (const void *) begin, end - begin };
    }
    mr.resize(n_ranges);
#if defined(_WIN32)
    // PrefetchVirtualMemory on Windows serializes large scattered range lists and triggers
    // cluster read-ahead amplification, slowing random PLE gathers by ~3x. Limit to small lists.
    if (mr.size() > 64) {
        return;
    }
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    entries.reserve(mr.size());
    for (const auto & range : mr) {
        entries.push_back({ const_cast<PVOID>(range.addr), (SIZE_T) range.size });
    }
    if (!entries.empty() && !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
        LLAMA_LOG_WARN("llama_prefetch: PrefetchVirtualMemory failed: %s\n",
                llama_format_win_err(GetLastError()).c_str());
    }
#else
    for (const auto & range : mr) {
        // TODO: in a follow-up, use posix_madvise(.., POSIX_MADV_WILLNEED) to match the rest of this file
        if (madvise(const_cast<void *>(range.addr), range.size, MADV_WILLNEED) != 0) {
            LLAMA_LOG_WARN("llama_prefetch: madvise(MADV_WILLNEED) failed: %s\n", strerror(errno));
            return;
        }
    }
#endif
#else
    GGML_UNUSED(mr);
#endif
}

// llama_lazy_row_reader

struct llama_lazy_row_reader::impl {
#if defined(_WIN32)
    HANDLE    h_file         = INVALID_HANDLE_VALUE;
    HANDLE    h_iocp         = nullptr;
    uint8_t * slab           = nullptr;
    uint64_t  data_offs      = 0;
    uint64_t  file_size      = 0;
    size_t    row_bytes      = 0;
    size_t    row_stride     = 0;
    int64_t   n_rows_total   = 0;
    size_t    alignment      = 4096;
    size_t    max_read_bytes = 0;
    size_t    queue_depth    = 0;
    bool      valid          = false;

    // direct-mapped hot-row cache in RAM to absorb repeated n-grams across turns
    size_t               cache_slots = 0;
    size_t               cache_mask  = 0;
    std::vector<int32_t> cache_tags;
    std::vector<uint8_t> cache_data;

    struct io_slot {
        OVERLAPPED ov;
        size_t     job_idx;
        uint32_t   req_end;
    };

    struct miss_ref {
        int32_t row_id;
        size_t  out_pos;
    };

    struct uniq_row {
        int32_t  row_id;
        uint64_t file_pos;
        size_t   ref_begin;
        size_t   ref_end;
    };

    struct read_job {
        uint64_t aligned_pos;
        DWORD    read_len;
        size_t   uniq_begin;
        size_t   uniq_end;
    };

    std::mutex            mtx;
    std::vector<io_slot>  slots;
    std::vector<miss_ref> misses;
    std::vector<uniq_row> uniqs;
    std::vector<read_job> jobs;

    static size_t align_up(size_t v, size_t a) {
        return (v + a - 1) & ~(a - 1);
    }

    static size_t cache_slot_for(int32_t row_id, size_t mask) {
        uint32_t h = (uint32_t) row_id * 2654435761u;
        h ^= h >> 16;
        return (size_t) (h & (uint32_t) mask);
    }

    impl(const char * fname, uint64_t data_offs, size_t row_bytes, size_t row_stride, int64_t n_rows_total)
        : data_offs(data_offs), row_bytes(row_bytes), row_stride(row_stride), n_rows_total(n_rows_total) {
        if (!fname || row_bytes == 0 || row_stride < row_bytes || n_rows_total <= 0) {
            return;
        }

        const int wlen = MultiByteToWideChar(CP_UTF8, 0, fname, -1, nullptr, 0);
        if (wlen <= 0) {
            return;
        }
        std::vector<wchar_t> wpath((size_t) wlen);
        MultiByteToWideChar(CP_UTF8, 0, fname, -1, wpath.data(), wlen);

        h_file = CreateFileW(
            wpath.data(),
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr,
            OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
            nullptr);
        if (h_file == INVALID_HANDLE_VALUE) {
            return;
        }

        LARGE_INTEGER fsz {};
        if (!GetFileSizeEx(h_file, &fsz) || fsz.QuadPart <= 0) {
            cleanup();
            return;
        }
        file_size = (uint64_t) fsz.QuadPart;

        const uint64_t last_end = data_offs + (uint64_t) (n_rows_total - 1) * row_stride + row_bytes;
        if (last_end > file_size) {
            cleanup();
            return;
        }

        alignment = 4096;
#if defined(NTDDI_VERSION) && defined(NTDDI_WIN8) && (NTDDI_VERSION >= NTDDI_WIN8)
        FILE_STORAGE_INFO storage_info {};
        if (GetFileInformationByHandleEx(h_file, FileStorageInfo, &storage_info, sizeof(storage_info))) {
            const size_t a = std::max<size_t>({
                4096,
                (size_t) storage_info.LogicalBytesPerSector,
                (size_t) storage_info.PhysicalBytesPerSectorForAtomicity,
            });
            if (a >= 4096 && (a & (a - 1)) == 0 && a <= 65536) {
                alignment = a;
            }
        }
#endif

        max_read_bytes = align_up(alignment - 1 + row_bytes, alignment);
        if (max_read_bytes > 4 * 1024 * 1024) {
            cleanup();
            return;
        }

        queue_depth = max_read_bytes <= 16384 ? 256 : std::max<size_t>(16, (4 * 1024 * 1024) / max_read_bytes);

        h_iocp = CreateIoCompletionPort(h_file, nullptr, 0, 1);
        if (!h_iocp) {
            cleanup();
            return;
        }

        slab = (uint8_t *) VirtualAlloc(nullptr, queue_depth * max_read_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!slab) {
            cleanup();
            return;
        }

        slots.resize(queue_depth);

        // allocate up to 36 MiB direct-mapped raw-row cache (262144 slots for 136-byte Q8_0 rows)
        if (row_bytes <= 65536) {
            size_t cap = (36ull * 1024 * 1024) / row_bytes;
            size_t p2 = 1;
            while (p2 * 2 <= cap) {
                p2 *= 2;
            }
            if (p2 >= 1024) {
                cache_slots = p2;
                cache_mask  = p2 - 1;
                cache_tags.assign(cache_slots, -1);
                cache_data.resize(cache_slots * row_bytes);
            }
        }

        valid = true;
    }

    void cleanup() {
        if (slab) {
            VirtualFree(slab, 0, MEM_RELEASE);
            slab = nullptr;
        }
        if (h_iocp) {
            CloseHandle(h_iocp);
            h_iocp = nullptr;
        }
        if (h_file != INVALID_HANDLE_VALUE) {
            CloseHandle(h_file);
            h_file = INVALID_HANDLE_VALUE;
        }
        valid = false;
    }

    ~impl() {
        cleanup();
    }

    static void decode_row(const void * raw, float * dst, ggml_type type, int64_t ne0, ggml_to_float_t to_float) {
        if (type == GGML_TYPE_F32) {
            std::memcpy(dst, raw, (size_t) ne0 * sizeof(float));
        } else {
            to_float(raw, dst, ne0);
        }
    }

    bool gather_f32(const int32_t * rows, size_t n_rows, ggml_type type, int64_t ne0, float * dst_f32) {
        if (!valid || !rows || !dst_f32 || n_rows == 0) {
            return valid && n_rows == 0;
        }
        if (ne0 <= 0 || ggml_row_size(type, ne0) != row_bytes) {
            return false;
        }

        ggml_to_float_t to_float = nullptr;
        if (type != GGML_TYPE_F32) {
            to_float = ggml_get_type_traits(type)->to_float;
            if (!to_float) {
                return false;
            }
        }

        std::lock_guard<std::mutex> lock(mtx);

        misses.clear();
        for (size_t i = 0; i < n_rows; ++i) {
            const int32_t r = rows[i];
            if (r < 0 || r >= n_rows_total) {
                return false;
            }
            if (cache_slots > 0) {
                const size_t cslot = cache_slot_for(r, cache_mask);
                if (cache_tags[cslot] == r) {
                    decode_row(cache_data.data() + cslot * row_bytes, dst_f32 + i * (size_t) ne0, type, ne0, to_float);
                    continue;
                }
            }
            misses.push_back({ r, i });
        }

        if (misses.empty()) {
            return true;
        }

        std::sort(misses.begin(), misses.end(), [](const miss_ref & a, const miss_ref & b) {
            return a.row_id < b.row_id;
        });

        uniqs.clear();
        for (size_t i = 0; i < misses.size(); ) {
            const int32_t r = misses[i].row_id;
            size_t j = i + 1;
            while (j < misses.size() && misses[j].row_id == r) {
                ++j;
            }
            uniqs.push_back({ r, data_offs + (uint64_t) r * row_stride, i, j });
            i = j;
        }

        const uint64_t align_mask = ~(uint64_t) (alignment - 1);
        jobs.clear();
        for (size_t i = 0; i < uniqs.size(); ) {
            const uint64_t a_start = uniqs[i].file_pos & align_mask;
            uint64_t a_end = (uniqs[i].file_pos + row_bytes + alignment - 1) & align_mask;
            size_t j = i + 1;
            while (j < uniqs.size()) {
                const uint64_t next_end = (uniqs[j].file_pos + row_bytes + alignment - 1) & align_mask;
                if (next_end - a_start > max_read_bytes) {
                    break;
                }
                a_end = next_end;
                ++j;
            }
            jobs.push_back({ a_start, (DWORD) (a_end - a_start), i, j });
            i = j;
        }

        size_t next_job = 0;
        size_t inflight = 0;
        bool   io_ok    = true;

        std::vector<uint8_t> slot_active(queue_depth, 0);

        auto submit = [&](size_t s) -> bool {
            if (next_job >= jobs.size()) {
                return false;
            }
            const size_t jidx = next_job++;
            const read_job & job = jobs[jidx];
            const uniq_row & last_u = uniqs[job.uniq_end - 1];

            slots[s].ov = {};
            slots[s].ov.Offset     = (DWORD) (job.aligned_pos & 0xFFFFFFFFull);
            slots[s].ov.OffsetHigh = (DWORD) (job.aligned_pos >> 32);
            slots[s].job_idx       = jidx;
            slots[s].req_end       = (uint32_t) ((last_u.file_pos - job.aligned_pos) + row_bytes);

            BOOL ok = ReadFile(h_file, slab + s * max_read_bytes, job.read_len, nullptr, &slots[s].ov);
            if (!ok && GetLastError() != ERROR_IO_PENDING) {
                io_ok = false;
                return false;
            }
            slot_active[s] = 1;
            ++inflight;
            return true;
        };

        const size_t initial = std::min(queue_depth, jobs.size());
        for (size_t s = 0; s < initial && io_ok; ++s) {
            submit(s);
        }

        OVERLAPPED_ENTRY done[64];
        while (inflight > 0) {
            ULONG n_done = 0;
            if (!GetQueuedCompletionStatusEx(h_iocp, done, 64, &n_done, INFINITE, FALSE)) {
                io_ok = false;
                CancelIoEx(h_file, nullptr);
                // drain cancelled IRPs before returning so OVERLAPPED / slab stay valid
                for (size_t s = 0; s < queue_depth; ++s) {
                    if (slot_active[s]) {
                        DWORD dummy = 0;
                        GetOverlappedResult(h_file, &slots[s].ov, &dummy, TRUE);
                        slot_active[s] = 0;
                    }
                }
                break;
            }
            for (ULONG k = 0; k < n_done; ++k) {
                io_slot * sl = (io_slot *) done[k].lpOverlapped;
                const size_t s = (size_t) (sl - slots.data());
                slot_active[s] = 0;
                --inflight;

                if (io_ok) {
                    if (done[k].dwNumberOfBytesTransferred < sl->req_end) {
                        io_ok = false;
                        CancelIoEx(h_file, nullptr);
                        continue;
                    }
                    const read_job & job = jobs[sl->job_idx];
                    const uint8_t * buf = slab + s * max_read_bytes;
                    for (size_t ui = job.uniq_begin; ui < job.uniq_end; ++ui) {
                        const uniq_row & u = uniqs[ui];
                        const uint8_t * raw = buf + (u.file_pos - job.aligned_pos);
                        if (cache_slots > 0) {
                            const size_t cslot = cache_slot_for(u.row_id, cache_mask);
                            cache_tags[cslot] = u.row_id;
                            std::memcpy(cache_data.data() + cslot * row_bytes, raw, row_bytes);
                        }
                        for (size_t ri = u.ref_begin; ri < u.ref_end; ++ri) {
                            decode_row(raw, dst_f32 + misses[ri].out_pos * (size_t) ne0, type, ne0, to_float);
                        }
                    }
                    submit(s);
                }
            }
        }

        return io_ok;
    }
#else
    impl(const char *, uint64_t, size_t, size_t, int64_t) {}
    bool valid = false;
    bool gather_f32(const int32_t *, size_t, ggml_type, int64_t, float *) { return false; }
#endif
};

llama_lazy_row_reader::llama_lazy_row_reader(
        const char * fname, uint64_t data_offs, size_t row_bytes, size_t row_stride, int64_t n_rows_total) :
    pimpl(std::make_unique<impl>(fname, data_offs, row_bytes, row_stride, n_rows_total)) {}

llama_lazy_row_reader::~llama_lazy_row_reader() = default;

bool llama_lazy_row_reader::ok() const {
    return pimpl && pimpl->valid;
}

bool llama_lazy_row_reader::gather_f32(
        const int32_t * rows, size_t n_rows, ggml_type type, int64_t ne0, float * dst_f32) {
    return pimpl && pimpl->gather_f32(rows, n_rows, type, ne0, dst_f32);
}
