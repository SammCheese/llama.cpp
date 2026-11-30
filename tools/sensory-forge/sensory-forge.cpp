// Native C++ sensory control vector harvester, auditor, and causal optimizer for llama.cpp.
// Supports drop-in sense JSON folders, one-line model-bootstrapped sense creation,
// prefix-shared batched harvesting, cached thought-axis calibration, incremental
// Gram-Schmidt / Symmetric Lowdin orthogonalization against existing GGUFs,
// model-free vector algebra (--combine), closed-loop causal KL optimization,
// and live HTTP hot-loading into sensory_payload.dll (--push).

#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Sense dataset representation & curated defaults
// ---------------------------------------------------------------------------

struct sense_dataset {
    std::string description;
    std::string system_hint;
    std::vector<std::string> probe_words;
    std::vector<std::string> positive;
    std::vector<std::string> negative;
    // Optional per-sense overrides (-1 / empty means inherit global setting)
    int il_start = -1;
    int il_end = -1;
    std::string scale_mode;
};

static const std::vector<std::string> DEFAULT_USER_PROMPTS = {
    "Stay with me for a moment and describe what you notice right now.",
    "Pause for a second. How does the present moment feel to you?",
    "Keep talking naturally, just let me know what is happening right now.",
    "Take a brief moment to check in with your immediate awareness.",
    "Without overthinking it, continue from what you are noticing right now.",
    "Tell me what stands out to you in this exact second.",
};

static const std::vector<std::string> DEFAULT_STEMS = {
    " Right now, it feels ",
};

// Concrete, ordinary baseline states with ZERO negation words (avoids "pink elephant" cancellation)
static const std::vector<std::string> DEFAULT_NEUTRAL_BASELINES = {
    "I sit comfortably at a wooden desk while glancing over a plain sheet of notes.",
    "My hands rest easily on the armrests as I listen to faint footsteps down the hall.",
    "I look across the quiet room toward a shelf of neatly aligned hardcover books.",
    "I pause beside the window and watch steady afternoon light fall across the floor.",
    "My posture stays relaxed in the chair while a small wall clock ticks evenly nearby.",
    "I trace the edge of a ceramic mug sitting near the corner of the table.",
    "I stand comfortably in the hallway, sorting through a simple list of daily errands.",
    "I lean back slightly in the chair while reviewing a straightforward plan for tomorrow.",
    "My gaze settles on a framed print hanging evenly along the painted wall.",
    "I hold a dark ink pen lightly above an open notebook page while thinking ahead.",
    "I wait calmly by the doorway as ordinary indoor sounds drift from the next room.",
    "My shoulders rest evenly while I read through a short calendar of upcoming dates.",
    "I sit quietly at the kitchen table, noticing the smooth grain of the wooden surface.",
    "I fold a loose sheet of paper cleanly along the crease and set it beside the lamp.",
    "I look down at a simple map spread flat across the counter under steady light.",
    "My elbows rest on the desk while I organize three small folders into a neat stack.",
    "I stand near the bookshelf, reading the printed titles along the middle row.",
    "I settle evenly into the seat and listen to the regular hum of the hallway vent.",
    "I glance at the wristwatch on my wrist and check the time against the wall clock.",
    "I rest my palms flat against the smooth tabletop while waiting for the next question.",
};

// Identical neutral assistant continuations used by `--framing state` (zero lexical confounding)
static const std::vector<std::string> DEFAULT_STATE_CONTINUATIONS = {
    "Looking at the overall plan, there are a couple of practical details worth keeping in mind first.",
    "From what we covered earlier, the timeline looks straightforward once the main pieces are lined up.",
    "If we take it step by step, the first part is mostly about checking the basic assumptions.",
    "As far as the next stage goes, keeping things simple usually makes the whole process smoother.",
    "Thinking back to the earlier notes, most of the key points are already in the right order.",
    "When you compare the two options side by side, the differences are pretty clear right away.",
    "Before changing anything major, it helps to double check how the smaller parts fit together.",
    "In practice, starting with a clean baseline makes it much easier to see what actually shifts.",
    "We can walk through each item in order so nothing important gets skipped along the way.",
    "Once the initial setup is out of the way, the rest of the sequence tends to fall into place.",
    "Going back to your earlier question, the main tradeoff comes down to clarity versus speed.",
    "If we keep the scope focused, we can test the idea quickly and adjust from there.",
    "Looking closely at the structure, the middle section is where most of the work happens.",
    "One easy way to approach this is to split the task into two or three short passes.",
    "After reviewing the summary, everything seems consistent with what we expected to see.",
    "It usually pays to verify the small edge cases early before scaling the pattern up.",
    "At this point, the cleanest move is to keep the format consistent across every entry.",
    "Whenever a setup gets crowded, trimming it back to the essentials tends to clarify things.",
    "Taking a quick look at the layout, the spacing and alignment already match the template.",
    "To wrap up this part, we just need to confirm the order and move on to the next step.",
};

static const std::vector<std::string> DEFAULT_THOUGHT_NEUTRAL = {
    "The morning light settles evenly across the wooden table near the window.",
    "Each item on the shelf is arranged in a simple, orderly sequence from left to right.",
    "Water moves steadily through the narrow channel toward the lower basin.",
    "The notebook lies open to a fresh page beside a dark ink pen.",
    "Footsteps echo faintly down the long corridor before fading into silence.",
    "A small clock on the wall marks the passing seconds with a steady rhythm.",
    "The map shows three separate roads meeting near the edge of the valley.",
    "Clouds drift slowly overhead while the distant horizon remains clear.",
    "The glass holds clear water without ripples on its flat surface.",
    "Several folders rest neatly stacked near the corner of the desk.",
    "A quiet breeze shifts the curtains slightly along the open frame.",
    "The train arrives right on schedule along the second platform.",
    "Pages turn smoothly as the reader scans each paragraph in order.",
    "The lantern casts a soft circle of light across the stone steps.",
    "Trees line both sides of the gravel path leading past the garden.",
    "A single key hangs from the brass hook beside the main doorway.",
    "The compass needle settles cleanly toward the northern ridge.",
    "Fresh paper stacks evenly inside the tray beside the workbench.",
    "Soft rain taps lightly against the roof tiles throughout the afternoon.",
    "The bridge spans the quiet river in one clean, uninterrupted arch.",
};

// Matched mundane scenes (purple/metaphorical vs plain/literal) used to extract prose_axis
static const std::vector<std::string> DEFAULT_PROSE_PURPLE = {
    "Golden afternoon light weaves an ethereal tapestry across the floor like a whispered sonnet of time.",
    "The porcelain cup cradles a dark, intoxicating elixir whose luminous steam dances like ghostly tendrils.",
    "A delicate symphony of silver droplets cascades against the glass in a melancholic, unspoken lullaby.",
    "Distant footsteps drift through the shadowy labyrinth of the hall like phantom echoes of another realm.",
    "The wall clock breathes an inexorable, poetic cadence, each tick a shimmering jewel falling into the abyss.",
    "Rows of weathered volumes stand in reverent embrace, a silent cathedral of ink and forgotten alchemy.",
    "A subtle, mysterious draft slips past the window like a velvet veil brushing against the slumbering room.",
    "Blank pages gleam with an ineffable promise, a pale ocean waiting for the crescendo of dark ink.",
    "The desk lamp pours a celestial halo of amber radiance over the cluttered landscape of paper.",
    "Heavy wooden panels guard the threshold like an ancient sentinel steeped in quiet, indescribable gravity.",
    "Footfalls ascend the timber steps in a curious, rhythmic melody reminiscent of a distant storm.",
    "The kettle hums a rising chorus of silver vapor, an effervescent prelude to a gentle moment of solace.",
    "The worn chair offers an enveloping, gossamer sanctuary where the weary mind dissolves into stillness.",
    "Pale fabric sways beside the open sill like a luminous wing caught in an elusive, enchanted current.",
    "Brass keys chime with a delicate resonance, a tiny kaleidoscope of sound sparkling in the hush.",
    "The folded coat rests over the rail like a quiet, unspoken reminder of journeys through twilight.",
};

static const std::vector<std::string> DEFAULT_PROSE_PLAIN = {
    "Afternoon sunlight falls across the wooden floor next to the window.",
    "The ceramic mug holds black coffee with thin steam rising from the surface.",
    "Rain hits the window glass steadily outside the room.",
    "Someone walks down the hallway and the footsteps fade near the stairs.",
    "The wall clock ticks once per second above the doorway.",
    "Hardcover books sit upright in two straight rows on the wooden shelf.",
    "Cool air moves through the cracked window into the room.",
    "The notebook is open to a blank sheet of lined paper next to a pen.",
    "The desk lamp lights up the stack of printed pages on the table.",
    "The heavy front door closes firmly against the frame.",
    "Boots clomp up the wooden stairs from the ground floor.",
    "The electric kettle hums as the water inside begins to boil.",
    "The office chair sits squarely in front of the desk.",
    "The white curtain moves slightly next to the open window frame.",
    "Two brass keys clink together on the hook by the door.",
    "The grey jacket hangs neatly over the back of the chair.",
};

static std::map<std::string, sense_dataset> default_sensory_concepts() {
    std::map<std::string, sense_dataset> out;

    out["warm_touch"] = {
        "a sudden, comforting warm hand resting gently against the skin, radiating steady soothing heat",
        "You just felt a sudden, comforting warm hand resting gently against your shoulder, radiating steady soothing heat. React naturally in 1-2 short sentences.",
        {"warm", "warmth", "heat", "soft", "gentle", "comfort", "touch", "hand", "soothing", "cozy"},
        {
            "A sudden, comforting warmth presses gently against my shoulder, radiating steady heat.",
            "I feel the unmistakable warmth of a gentle hand resting directly against my arm.",
            "Soothing, sun-heated warmth spreads slowly across my skin from close physical contact.",
            "A soft, warm palm settles over my back, carrying calm, lingering body heat.",
            "Gentle warmth radiates inward where something heated rests steadily against my cheek.",
            "An enveloping, cozy thermal warmth wraps softly around my fingers and wrist.",
            "Warmth blooms smoothly across my chest from a steady, reassuring physical embrace.",
            "The quiet, heavy warmth of heated skin presses softly and steadily against mine.",
            "A mellow, glowing heat transfers gently through direct, unhurried tactile contact.",
            "Soft, comforting warmth lingers right at the point of gentle pressure on my hand.",
            "A steady, pleasant radiant heat warms my neck like sunlight resting directly on skin.",
            "Gentle, warm pressure settles smoothly against my side, relaxing every bit of tension.",
            "I sense a rich, soothing warmth pooling gently wherever the soft touch rests.",
            "Warm, calm physical contact spreads a mellow wave of heat across my forearm.",
            "A comforting, hearth-like warmth presses lightly and continuously against my palm.",
            "Soft thermal warmth seeps steadily into my skin from a quiet, close touch.",
            "A tender, heated pressure rests comfortably against my shoulder with gentle weight.",
            "Pleasant, lingering body warmth radiates calmly from the steady touch on my wrist.",
            "I feel a warm, reassuring closeness pressing softly with gentle, even heat.",
            "A soft blanket of radiant warmth settles smoothly directly over my chilled skin.",
        },
        DEFAULT_NEUTRAL_BASELINES,
        -1, -1, "",
    };

    out["sharp_jolt"] = {
        "a sudden, sharp static shock snapping against the skin, causing an instant flinch",
        "You just felt a sudden, sharp static shock snap against your skin, making you flinch in startle. React naturally in 1-2 short sentences.",
        {"sharp", "shock", "jolt", "flinch", "startle", "snap", "static", "sting", "sudden", "zap"},
        {
            "A sudden, sharp static shock snaps right against my skin, making me flinch instantly!",
            "An abrupt, stinging prickle of electricity jolts straight through my arm without warning!",
            "A crisp, startling tap strikes my shoulder out of nowhere and snaps my attention rigid!",
            "A sharp, high-voltage tactile snap cuts straight across my fingers in a split second!",
            "I am jolted suddenly by a brisk, pointed poke jabbing sharply against my ribs!",
            "A piercing spark of static zaps my wrist, triggering an immediate, involuntary flinch!",
            "An unexpected, sharp needle-like prickle strikes the back of my neck in an instant!",
            "A sudden, crisp percussive snap pops against my palm, jarring my train of thought!",
            "A fast, electric sting flashes across my knuckles and makes me jerk back sharply!",
            "An abrupt, sharp rap taps forcefully against my elbow with startling suddenness!",
            "A sudden burst of crackling static bites sharply into my fingertips without warning!",
            "A quick, sharp pinch snaps against my forearm, sending an instant jolt of alertness!",
            "A brisk, stinging zap jumps across my skin and snaps every reflex wide awake!",
            "An instant, sharp tactile jolt hits my collarbone like a sudden metallic spark!",
            "A startling, crisp flick strikes my cheek out of nowhere, breaking my focus immediately!",
            "A sudden, biting static discharge snaps sharply right across the back of my hand!",
            "An abrupt, jagged prickle jolts my shoulder, causing a fast, reflex twitch!",
            "A sharp, explosive little shock pops against my thumb and pulls me upright instantly!",
            "A sudden, stinging tap strikes my side sharply, sending a quick spike of shock!",
            "A crisp, sudden electric prick zaps my ear and jolts my attention right now!",
        },
        DEFAULT_NEUTRAL_BASELINES,
        -1, -1, "",
    };

    out["chilled_breeze"] = {
        "a sudden wave of freezing icy air sweeping across the skin, raising goosebumps and a shiver",
        "You just felt a sudden wave of freezing icy air wash across your neck and arms, making you shiver. React naturally in 1-2 short sentences.",
        {"cold", "chill", "chilled", "freezing", "icy", "breeze", "shiver", "frost", "goosebumps", "draft"},
        {
            "A sudden wave of freezing air washes over my neck, raising goosebumps immediately.",
            "The crisp, biting chill of an icy draft sweeps across my skin and makes me shiver.",
            "Frost-cold air rushes swiftly over my arms, draining away every trace of warmth.",
            "A sharp, glacial breeze curls around my shoulders, sending a cold tingle down my spine.",
            "Icy air brushes briskly across my face, stinging faintly with crisp winter cold.",
            "A brisk, frigid current of air flows across my wrists and leaves my skin cold and tight.",
            "Cold, crystalline draft air sweeps past my back, triggering an involuntary shiver.",
            "A sudden pocket of freezing wind cuts gently across my cheeks with sharp coolness.",
            "Brisk, sub-zero air drifts steadily over my hands, numbing the surface with chill.",
            "A piercing stream of cold air ripples across my collarbone, raising fine goosebumps.",
            "An unmistakable, frosty breeze flows around my neck like opening a door into snow.",
            "Crisp, icy air slides swiftly down my forearms, leaving a sharp, shivering chill.",
            "A cold, sweeping draft washes over my temples, bringing crisp winter air instantly.",
            "Frigid, clean air moves briskly across my skin, chilling every exposed surface fast.",
            "A sudden gust of ice-cold air kisses my knuckles and sends a shiver through me.",
            "Sharp, frosty air currents drift across my shoulders, dropping my surface temperature fast.",
            "A cool, biting breeze coils around my throat, crisp and unmistakably freezing.",
            "I feel a rapid wave of frosty chill rolling cleanly across my back and arms.",
            "A wintry rush of cold air brushes past my ears, crisp enough to make me shudder.",
            "Thin, icy air streams steadily across my palms, leaving a sharp frost-like coolness.",
        },
        DEFAULT_NEUTRAL_BASELINES,
        -1, -1, "",
    };

    return out;
}

static std::string trim_str(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

static std::string sanitize_id(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '_' || c == '-') {
            out.push_back((char) std::tolower(c));
        } else if (std::isspace(c)) {
            out.push_back('_');
        }
    }
    return out.empty() ? "sense" : out;
}

static sense_dataset parse_sense_json(const json & j) {
    sense_dataset ds;
    if (j.contains("description") && j["description"].is_string()) {
        ds.description = j["description"].get<std::string>();
    }
    if (j.contains("system_hint") && j["system_hint"].is_string()) {
        ds.system_hint = j["system_hint"].get<std::string>();
    }
    if (j.contains("probe_words") && j["probe_words"].is_array()) {
        ds.probe_words = j["probe_words"].get<std::vector<std::string>>();
    }
    if (j.contains("positive") && j["positive"].is_array()) {
        ds.positive = j["positive"].get<std::vector<std::string>>();
    }
    if (j.contains("negative") && j["negative"].is_array()) {
        ds.negative = j["negative"].get<std::vector<std::string>>();
    }
    if (j.contains("il_start") && j["il_start"].is_number_integer()) {
        ds.il_start = j["il_start"].get<int>();
    }
    if (j.contains("il_end") && j["il_end"].is_number_integer()) {
        ds.il_end = j["il_end"].get<int>();
    }
    if (j.contains("scale_mode") && j["scale_mode"].is_string()) {
        ds.scale_mode = j["scale_mode"].get<std::string>();
    }
    if (ds.system_hint.empty() && !ds.description.empty()) {
        ds.system_hint = "You suddenly experience " + ds.description + ". React abruptly and naturally in 1 short sentence.";
    }
    return ds;
}

static json serialize_sense_json(const std::string & name, const sense_dataset & ds) {
    json j = {
        {"name", name},
        {"description", ds.description},
        {"system_hint", ds.system_hint},
        {"probe_words", ds.probe_words},
        {"positive", ds.positive},
        {"negative", ds.negative},
    };
    if (ds.il_start > 0) j["il_start"] = ds.il_start;
    if (ds.il_end > 0) j["il_end"] = ds.il_end;
    if (!ds.scale_mode.empty()) j["scale_mode"] = ds.scale_mode;
    return j;
}

static bool load_senses_from_file(const fs::path & file_path, std::map<std::string, sense_dataset> & concepts) {
    std::ifstream f(file_path);
    if (!f) {
        fprintf(stderr, "[!] Failed to open sense JSON: %s\n", file_path.string().c_str());
        return false;
    }
    json j;
    try {
        f >> j;
    } catch (const std::exception & e) {
        fprintf(stderr, "[!] Failed to parse JSON '%s': %s\n", file_path.string().c_str(), e.what());
        return false;
    }
    if (!j.is_object()) {
        return false;
    }

    // Single-sense file format if it directly contains positive/negative/description/system_hint
    if (j.contains("positive") || j.contains("negative") || j.contains("description") || j.contains("system_hint")) {
        std::string name = (j.contains("name") && j["name"].is_string())
            ? sanitize_id(j["name"].get<std::string>())
            : sanitize_id(file_path.stem().string());
        concepts[name] = parse_sense_json(j);
        return true;
    }

    // Multi-sense map format: { "sense_a": { ... }, "sense_b": { ... } }
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.value().is_object()) {
            concepts[sanitize_id(it.key())] = parse_sense_json(it.value());
        }
    }
    return true;
}

static bool load_senses_from_dir(const fs::path & dir_path, std::map<std::string, sense_dataset> & concepts) {
    if (!fs::exists(dir_path) || !fs::is_directory(dir_path)) {
        fprintf(stderr, "[!] Senses directory not found: %s\n", dir_path.string().c_str());
        return false;
    }
    int loaded = 0;
    for (const auto & entry : fs::directory_iterator(dir_path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".json") {
            if (load_senses_from_file(entry.path(), concepts)) {
                ++loaded;
            }
        }
    }
    printf("[+] Loaded %d sense file(s) from %s\n", loaded, dir_path.string().c_str());
    return true;
}

static bool dump_default_senses(const fs::path & dir_path) {
    fs::create_directories(dir_path);
    auto defaults = default_sensory_concepts();
    for (const auto & [name, ds] : defaults) {
        fs::path out_p = dir_path / (name + ".json");
        std::ofstream f(out_p);
        if (!f) {
            fprintf(stderr, "[!] Failed to write %s\n", out_p.string().c_str());
            return false;
        }
        f << serialize_sense_json(name, ds).dump(2) << "\n";
        printf("[+] Wrote default sense template: %s\n", out_p.string().c_str());
    }
    return true;
}

// ---------------------------------------------------------------------------
// Dense linear algebra helpers (pure C++, double precision internally)
// ---------------------------------------------------------------------------

using Vec = std::vector<float>;
using Mat = std::vector<Vec>;

static double dot_f(const Vec & a, const Vec & b) {
    double s = 0.0;
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        s += (double) a[i] * (double) b[i];
    }
    return s;
}

static double norm_f(const Vec & a) {
    return std::sqrt(dot_f(a, a));
}

static Vec unit_f(const Vec & a) {
    const double n = norm_f(a) + 1e-8;
    Vec out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = (float) ((double) a[i] / n);
    }
    return out;
}

static Vec sub_f(const Vec & a, const Vec & b) {
    Vec out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] - b[i];
    }
    return out;
}

static Vec scale_f(const Vec & a, double s) {
    Vec out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = (float) ((double) a[i] * s);
    }
    return out;
}

static bool solve_linear(std::vector<std::vector<double>> A, std::vector<double> b, std::vector<double> & x) {
    const size_t n = b.size();
    x.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        size_t pivot = i;
        double max_abs = std::abs(A[i][i]);
        for (size_t r = i + 1; r < n; ++r) {
            if (std::abs(A[r][i]) > max_abs) {
                max_abs = std::abs(A[r][i]);
                pivot = r;
            }
        }
        if (max_abs < 1e-12) return false;
        if (pivot != i) {
            std::swap(A[i], A[pivot]);
            std::swap(b[i], b[pivot]);
        }
        const double diag = A[i][i];
        for (size_t c = i; c < n; ++c) A[i][c] /= diag;
        b[i] /= diag;
        for (size_t r = 0; r < n; ++r) {
            if (r == i) continue;
            const double f = A[r][i];
            if (std::abs(f) < 1e-15) continue;
            for (size_t c = i; c < n; ++c) A[r][c] -= f * A[i][c];
            b[r] -= f * b[i];
        }
    }
    x = std::move(b);
    return true;
}

static void jacobi_eigh(
    std::vector<std::vector<double>> A,
    std::vector<double> & eigvals,
    std::vector<std::vector<double>> & eigvecs) {
    const size_t n = A.size();
    eigvecs.assign(n, std::vector<double>(n, 0.0));
    for (size_t i = 0; i < n; ++i) eigvecs[i][i] = 1.0;

    for (int iter = 0; iter < 100; ++iter) {
        size_t p = 0, q = 1;
        double max_off = 0.0;
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                if (std::abs(A[i][j]) > max_off) {
                    max_off = std::abs(A[i][j]);
                    p = i;
                    q = j;
                }
            }
        }
        if (max_off < 1e-12) break;

        const double app = A[p][p];
        const double aqq = A[q][q];
        const double apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
            ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
            : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;

        for (size_t k = 0; k < n; ++k) {
            if (k == p || k == q) continue;
            const double akp = A[k][p];
            const double akq = A[k][q];
            A[k][p] = A[p][k] = c * akp - s * akq;
            A[k][q] = A[q][k] = s * akp + c * akq;
        }
        for (size_t k = 0; k < n; ++k) {
            const double vkp = eigvecs[k][p];
            const double vkq = eigvecs[k][q];
            eigvecs[k][p] = c * vkp - s * vkq;
            eigvecs[k][q] = s * vkp + c * vkq;
        }
    }

    eigvals.resize(n);
    for (size_t i = 0; i < n; ++i) eigvals[i] = A[i][i];
}

static Vec estimate_unit_direction(
    const Mat & pos,
    const Mat & neg,
    const std::string & method,
    double lda_shrinkage = 0.85) {
    const size_t n = std::min(pos.size(), neg.size());
    const size_t d = pos[0].size();

    std::vector<double> mean_diff(d, 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < d; ++j) {
            mean_diff[j] += (double) pos[i][j] - (double) neg[i][j];
        }
    }
    for (double & v : mean_diff) v /= (double) n;

    auto to_unit_vec = [&](const std::vector<double> & w) {
        double sq = 0.0;
        for (double v : w) sq += v * v;
        const double inv = 1.0 / (std::sqrt(sq) + 1e-8);
        Vec out(d);
        for (size_t j = 0; j < d; ++j) out[j] = (float) (w[j] * inv);
        return out;
    };

    if (method == "raw_mean") return to_unit_vec(mean_diff);

    if (method == "diff_mean" || n < 2) {
        std::vector<double> acc(d, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double sq = 0.0;
            for (size_t j = 0; j < d; ++j) {
                const double dj = (double) pos[i][j] - (double) neg[i][j];
                sq += dj * dj;
            }
            const double inv = 1.0 / (std::sqrt(sq) + 1e-8);
            for (size_t j = 0; j < d; ++j) {
                acc[j] += ((double) pos[i][j] - (double) neg[i][j]) * inv;
            }
        }
        return to_unit_vec(acc);
    }

    // Shrinkage Fisher LDA via Woodbury identity in dual 2N x 2N space
    std::vector<double> mean_p(d, 0.0), mean_n(d, 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < d; ++j) {
            mean_p[j] += pos[i][j];
            mean_n[j] += neg[i][j];
        }
    }
    for (size_t j = 0; j < d; ++j) {
        mean_p[j] /= (double) n;
        mean_n[j] /= (double) n;
    }

    const size_t m = 2 * n;
    std::vector<std::vector<double>> Xc(m, std::vector<double>(d, 0.0));
    double trace_s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < d; ++j) {
            const double vp = (double) pos[i][j] - mean_p[j];
            const double vn = (double) neg[i][j] - mean_n[j];
            Xc[i][j] = vp;
            Xc[n + i][j] = vn;
            trace_s += vp * vp + vn * vn;
        }
    }

    const double denom = (double) std::max<size_t>(1, m - 2);
    const double avg_var = (trace_s / denom) / (double) std::max<size_t>(1, d);
    const double lam = std::max(1e-6, lda_shrinkage * avg_var);
    const double alpha = (1.0 - lda_shrinkage) / denom;
    if (alpha <= 1e-12) return to_unit_vec(mean_diff);

    std::vector<std::vector<double>> gram(m, std::vector<double>(m, 0.0));
    std::vector<double> xd(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        double s_xd = 0.0;
        for (size_t j = 0; j < d; ++j) s_xd += Xc[i][j] * mean_diff[j];
        xd[i] = s_xd;
        for (size_t k = i; k < m; ++k) {
            double s = 0.0;
            for (size_t j = 0; j < d; ++j) s += Xc[i][j] * Xc[k][j];
            gram[i][k] = gram[k][i] = s;
        }
        gram[i][i] += lam / alpha;
    }

    std::vector<double> sol;
    if (!solve_linear(gram, xd, sol)) return to_unit_vec(mean_diff);

    std::vector<double> w(d, 0.0);
    double align = 0.0;
    for (size_t j = 0; j < d; ++j) {
        double xt_sol = 0.0;
        for (size_t i = 0; i < m; ++i) xt_sol += Xc[i][j] * sol[i];
        w[j] = (mean_diff[j] - xt_sol) / lam;
        align += w[j] * mean_diff[j];
    }
    if (align < 0.0) {
        for (double & v : w) v = -v;
    }
    return to_unit_vec(w);
}

static Vec scrub_nuisance_axes(
    const Vec & dir,
    const Vec * thought_dir,
    const Vec * prose_dir,
    double & out_thought_overlap,
    double & out_prose_overlap) {
    out_thought_overlap = 0.0;
    out_prose_overlap = 0.0;
    Vec cur = unit_f(dir);

    std::vector<Vec> basis;
    if (thought_dir && thought_dir->size() == cur.size()) {
        Vec t = unit_f(*thought_dir);
        out_thought_overlap = std::abs(dot_f(cur, t));
        basis.push_back(std::move(t));
    }
    if (prose_dir && prose_dir->size() == cur.size()) {
        Vec p = unit_f(*prose_dir);
        out_prose_overlap = std::abs(dot_f(cur, p));
        // Orthogonalize prose against thought so projecting out both removes the full 2D subspace
        for (const auto & b : basis) {
            const double proj = dot_f(p, b);
            for (size_t i = 0; i < p.size(); ++i) {
                p[i] -= (float) (proj * (double) b[i]);
            }
        }
        if (norm_f(p) > 1e-6) {
            basis.push_back(unit_f(p));
        }
    }

    for (const auto & b : basis) {
        const double proj = dot_f(cur, b);
        for (size_t i = 0; i < cur.size(); ++i) {
            cur[i] -= (float) (proj * (double) b[i]);
        }
    }
    return unit_f(cur);
}

struct layer_audit {
    int layer = 0;
    double loo_cos_mean = 0.0;
    double loo_cos_min = 0.0;
    double loo_acc = 0.0;
    double snr = 0.0;
    double thought_scrubbed = 0.0;
    double prose_scrubbed = 0.0;
    double residual_norm = 0.0;
    double natural_shift = 0.0;
    double delta_origin_snr = 0.0;
    double applied_norm = 0.0;
    double causal_weight = 1.0;
    std::string status;
};

static void compute_and_audit_layer(
    int layer,
    const Mat & pos,
    const Mat & neg,
    const Mat * pos_delta,
    const Mat * neg_delta,
    const Vec * thought_dir,
    const Vec * prose_dir,
    double residual_norm,
    const std::string & method,
    const std::string & scale_mode,
    double residual_frac,
    Vec & out_scaled,
    Vec & out_unit,
    layer_audit & audit) {
    const size_t n = std::min(pos.size(), neg.size());
    Vec raw = estimate_unit_direction(pos, neg, method);
    double t_scrub = 0.0;
    double p_scrub = 0.0;
    Vec unit_dir = scrub_nuisance_axes(raw, thought_dir, prose_dir, t_scrub, p_scrub);
    out_unit = unit_dir;

    double sum_cos = 0.0;
    double min_cos = 1.0;
    int correct = 0;
    if (n >= 2) {
        Mat sub_p, sub_n;
        sub_p.reserve(n - 1);
        sub_n.reserve(n - 1);
        for (size_t i = 0; i < n; ++i) {
            sub_p.clear();
            sub_n.clear();
            for (size_t j = 0; j < n; ++j) {
                if (j == i) continue;
                sub_p.push_back(pos[j]);
                sub_n.push_back(neg[j]);
            }
            Vec sub_dir = estimate_unit_direction(sub_p, sub_n, method);
            double sub_t = 0.0, sub_p_ov = 0.0;
            Vec sub_clean = scrub_nuisance_axes(sub_dir, thought_dir, prose_dir, sub_t, sub_p_ov);
            Vec diff_i = sub_f(pos[i], neg[i]);
            const double c = dot_f(diff_i, sub_clean) / (norm_f(diff_i) + 1e-8);
            sum_cos += c;
            min_cos = std::min(min_cos, c);
            if (dot_f(diff_i, sub_clean) > 0.0) ++correct;
        }
        audit.loo_cos_mean = sum_cos / (double) n;
        audit.loo_cos_min = min_cos;
        audit.loo_acc = (double) correct / (double) n;
    } else {
        Vec diff_0 = sub_f(pos[0], neg[0]);
        const double c = dot_f(diff_0, unit_dir) / (norm_f(diff_0) + 1e-8);
        audit.loo_cos_mean = audit.loo_cos_min = c;
        audit.loo_acc = c > 0.0 ? 1.0 : 0.0;
    }

    std::vector<double> p_proj(n), n_proj(n);
    double mp = 0.0, mn = 0.0;
    for (size_t i = 0; i < n; ++i) {
        p_proj[i] = dot_f(pos[i], unit_dir);
        n_proj[i] = dot_f(neg[i], unit_dir);
        mp += p_proj[i];
        mn += n_proj[i];
    }
    mp /= (double) n;
    mn /= (double) n;
    double vp = 0.0, vn = 0.0;
    for (size_t i = 0; i < n; ++i) {
        vp += (p_proj[i] - mp) * (p_proj[i] - mp);
        vn += (n_proj[i] - mn) * (n_proj[i] - mn);
    }
    vp /= (double) n;
    vn /= (double) n;

    const double natural_shift = mp - mn;
    const double pooled_std = std::sqrt(0.5 * (vp + vn) + 1e-8);
    const double snr = natural_shift / pooled_std;

    double delta_snr = 0.0;
    if (pos_delta && neg_delta && pos_delta->size() == n && neg_delta->size() == n) {
        double mdp = 0.0, mdn = 0.0;
        std::vector<double> dp(n), dn(n);
        for (size_t i = 0; i < n; ++i) {
            dp[i] = dot_f((*pos_delta)[i], unit_dir);
            dn[i] = dot_f((*neg_delta)[i], unit_dir);
            mdp += dp[i];
            mdn += dn[i];
        }
        mdp /= (double) n;
        mdn /= (double) n;
        double vdp = 0.0, vdn = 0.0;
        for (size_t i = 0; i < n; ++i) {
            vdp += (dp[i] - mdp) * (dp[i] - mdp);
            vdn += (dn[i] - mdn) * (dn[i] - mdn);
        }
        vdp /= (double) n;
        vdn /= (double) n;
        delta_snr = (mdp - mdn) / std::sqrt(0.5 * (vdp + vdn) + 1e-8);
    }

    double scale = 1.0;
    if (scale_mode == "residual" && residual_norm > 0.0) {
        scale = residual_frac * residual_norm;
    } else if (scale_mode == "natural" && natural_shift > 0.0) {
        scale = natural_shift;
    }

    out_scaled = scale_f(unit_dir, scale);

    audit.layer = layer;
    audit.snr = snr;
    audit.thought_scrubbed = t_scrub;
    audit.prose_scrubbed = p_scrub;
    audit.residual_norm = residual_norm;
    audit.natural_shift = natural_shift;
    audit.delta_origin_snr = delta_snr;
    audit.applied_norm = norm_f(out_scaled);
    if (audit.loo_cos_mean >= 0.45 && audit.loo_acc >= 0.90 && audit.snr >= 1.5) {
        audit.status = "EXCELLENT";
    } else if (audit.loo_cos_mean >= 0.25 && audit.loo_acc >= 0.75 && audit.snr >= 0.8) {
        audit.status = "GOOD";
    } else {
        audit.status = "WEAK";
    }
}

// Symmetric (Lowdin) orthogonalization G^(-1/2) U across all senses per layer
static void lowdin_decorrelate(
    std::map<std::string, std::map<int, Vec>> & sense_units,
    std::map<std::string, std::map<int, Vec>> & sense_scaled,
    const std::map<std::string, std::map<int, double>> & sense_scales) {
    std::vector<std::string> names;
    std::set<int> all_layers;
    for (const auto & [name, layers] : sense_units) {
        names.push_back(name);
        for (const auto & [il, _] : layers) all_layers.insert(il);
    }
    if (names.size() < 2) return;

    for (int il : all_layers) {
        std::vector<std::string> present;
        for (const auto & n : names) {
            if (sense_units[n].count(il)) present.push_back(n);
        }
        const size_t k = present.size();
        if (k < 2) continue;
        const size_t d = sense_units[present[0]][il].size();

        std::vector<std::vector<double>> gram(k, std::vector<double>(k, 0.0));
        for (size_t i = 0; i < k; ++i) {
            for (size_t j = i; j < k; ++j) {
                gram[i][j] = gram[j][i] = dot_f(sense_units[present[i]][il], sense_units[present[j]][il]);
            }
        }

        std::vector<double> eigvals;
        std::vector<std::vector<double>> eigvecs;
        jacobi_eigh(gram, eigvals, eigvecs);

        std::vector<std::vector<double>> inv_sqrt_g(k, std::vector<double>(k, 0.0));
        for (size_t i = 0; i < k; ++i) {
            for (size_t j = 0; j < k; ++j) {
                double s = 0.0;
                for (size_t r = 0; r < k; ++r) {
                    if (eigvals[r] > 1e-8) {
                        s += eigvecs[i][r] * (1.0 / std::sqrt(eigvals[r])) * eigvecs[j][r];
                    }
                }
                inv_sqrt_g[i][j] = s;
            }
        }

        std::vector<Vec> orth(k, Vec(d, 0.0f));
        for (size_t i = 0; i < k; ++i) {
            for (size_t r = 0; r < k; ++r) {
                const double w = inv_sqrt_g[i][r];
                const Vec & src = sense_units[present[r]][il];
                for (size_t c = 0; c < d; ++c) {
                    orth[i][c] += (float) (w * (double) src[c]);
                }
            }
            orth[i] = unit_f(orth[i]);
        }

        for (size_t i = 0; i < k; ++i) {
            const std::string & n = present[i];
            sense_units[n][il] = orth[i];
            sense_scaled[n][il] = scale_f(orth[i], sense_scales.at(n).at(il));
        }
    }
}

// Incremental Gram-Schmidt orthogonalization: keeps existing senses untouched and projects
// only new senses orthogonal to the span of existing senses (plus Lowdin among new senses).
static void gram_schmidt_append_decorrelate(
    const std::map<std::string, std::map<int, Vec>> & existing_units,
    std::map<std::string, std::map<int, Vec>> & new_units,
    std::map<std::string, std::map<int, Vec>> & new_scaled,
    const std::map<std::string, std::map<int, double>> & new_scales) {
    std::set<int> all_layers;
    for (const auto & [_, layers] : new_units) {
        for (const auto & [il, _] : layers) all_layers.insert(il);
    }

    for (int il : all_layers) {
        // Build orthonormal basis for existing senses at layer il
        std::vector<Vec> basis;
        for (const auto & [_, layers] : existing_units) {
            auto it = layers.find(il);
            if (it == layers.end()) continue;
            Vec v = it->second;
            for (const auto & b : basis) {
                const double proj = dot_f(v, b);
                for (size_t c = 0; c < v.size(); ++c) {
                    v[c] -= (float) (proj * (double) b[c]);
                }
            }
            if (norm_f(v) > 1e-6) {
                basis.push_back(unit_f(v));
            }
        }

        for (auto & [name, layers] : new_units) {
            auto it = layers.find(il);
            if (it == layers.end()) continue;
            Vec v = it->second;
            for (const auto & b : basis) {
                if (b.size() != v.size()) continue;
                const double proj = dot_f(v, b);
                for (size_t c = 0; c < v.size(); ++c) {
                    v[c] -= (float) (proj * (double) b[c]);
                }
            }
            v = unit_f(v);
            it->second = v;
            new_scaled[name][il] = scale_f(v, new_scales.at(name).at(il));
        }
    }

    // If multiple new senses were forged together, symmetrically orthogonalize them too
    if (new_units.size() >= 2) {
        lowdin_decorrelate(new_units, new_scaled, new_scales);
    }
}

static std::pair<int, int> recommend_layer_band(const std::vector<layer_audit> & audits, int min_w = 4, int max_w = 10) {
    if (audits.empty()) return {1, 1};
    const int n = (int) audits.size();
    if (n <= min_w) return {audits.front().layer, audits.back().layer};

    const int lo = (n >= 12) ? (int) (0.15 * n) : 0;
    const int hi = (n >= 12) ? (int) (0.88 * n) : n;

    double best_score = -1e9;
    std::pair<int, int> best = {audits[lo].layer, audits[std::min(hi - 1, lo + min_w - 1)].layer};

    for (int i = lo; i < hi; ++i) {
        for (int w = min_w; w <= max_w && i + w <= hi; ++w) {
            const int j = i + w - 1;
            if (audits[j].layer - audits[i].layer != w - 1) continue;
            double sum = 0.0;
            for (int k = i; k <= j; ++k) {
                const auto & a = audits[k];
                const double origin_bonus = 1.0 + 0.25 * std::max(0.0, a.delta_origin_snr);
                sum += std::max(0.0, a.loo_cos_mean) * std::max(0.0, a.snr) * a.loo_acc * origin_bonus;
            }
            const double score = (sum / (double) w) * std::sqrt((double) w);
            if (score > best_score) {
                best_score = score;
                best = {audits[i].layer, audits[j].layer};
            }
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Standard llama.cpp controlvector GGUF read & write
// ---------------------------------------------------------------------------

struct loaded_cvec_meta {
    std::string model_hint;
    std::string sense_name;
    std::string scale_mode;
    int rec_il_start = -1;
    int rec_il_end = -1;
};

static bool load_cvec_gguf(
    const std::string & path,
    std::map<int, Vec> & out_layers,
    loaded_cvec_meta * out_meta = nullptr) {
    struct ggml_context * ctx_ggml = nullptr;
    struct gguf_init_params params = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &ctx_ggml,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(path.c_str(), params);
    if (!ctx_gguf) {
        return false;
    }

    if (out_meta) {
        auto get_str = [&](const char * k) -> std::string {
            const int64_t id = gguf_find_key(ctx_gguf, k);
            return (id >= 0 && gguf_get_kv_type(ctx_gguf, id) == GGUF_TYPE_STRING)
                ? std::string(gguf_get_val_str(ctx_gguf, id))
                : "";
        };
        auto get_i32 = [&](const char * k, int def) -> int {
            const int64_t id = gguf_find_key(ctx_gguf, k);
            if (id < 0) return def;
            const auto t = gguf_get_kv_type(ctx_gguf, id);
            if (t == GGUF_TYPE_INT32) return gguf_get_val_i32(ctx_gguf, id);
            if (t == GGUF_TYPE_UINT32) return (int) gguf_get_val_u32(ctx_gguf, id);
            return def;
        };
        out_meta->model_hint = get_str("controlvector.model_hint");
        out_meta->sense_name = get_str("sensory.name");
        out_meta->scale_mode = get_str("sensory.scale_mode");
        out_meta->rec_il_start = get_i32("sensory.recommended_il_start", -1);
        out_meta->rec_il_end = get_i32("sensory.recommended_il_end", -1);
    }

    out_layers.clear();
    const int64_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_gguf, i);
        if (!name || strncmp(name, "direction.", 10) != 0) continue;
        const int il = atoi(name + 10);
        if (il < 1) continue;
        struct ggml_tensor * t = ggml_get_tensor(ctx_ggml, name);
        if (!t || t->type != GGML_TYPE_F32 || !t->data) continue;
        const size_t n_elems = (size_t) ggml_nelements(t);
        Vec v(n_elems);
        std::memcpy(v.data(), t->data, n_elems * sizeof(float));
        out_layers[il] = std::move(v);
    }

    gguf_free(ctx_gguf);
    if (ctx_ggml) ggml_free(ctx_ggml);
    return !out_layers.empty();
}

static bool export_cvec_gguf(
    const std::string & path,
    const std::string & model_arch,
    const std::string & sense_name,
    const std::string & scale_mode,
    const std::map<int, Vec> & layer_vecs,
    std::pair<int, int> rec_band) {
    struct gguf_context * ctx_gguf = gguf_init_empty();
    if (!ctx_gguf) return false;

    gguf_set_val_str(ctx_gguf, "general.architecture", "controlvector");
    gguf_set_val_str(ctx_gguf, "controlvector.model_hint", model_arch.c_str());
    gguf_set_val_i32(ctx_gguf, "controlvector.layer_count", (int32_t) layer_vecs.size());
    gguf_set_val_str(ctx_gguf, "sensory.name", sense_name.c_str());
    gguf_set_val_str(ctx_gguf, "sensory.scale_mode", scale_mode.c_str());
    gguf_set_val_i32(ctx_gguf, "sensory.recommended_il_start", rec_band.first);
    gguf_set_val_i32(ctx_gguf, "sensory.recommended_il_end", rec_band.second);

    struct ggml_init_params gparams = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (layer_vecs.size() + 4),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * ctx_ggml = ggml_init(gparams);

    std::vector<Vec> owned_storage;
    owned_storage.reserve(layer_vecs.size());

    for (const auto & [il, vec] : layer_vecs) {
        if (il < 1 || vec.empty()) continue;
        owned_storage.push_back(vec);
        struct ggml_tensor * t = ggml_new_tensor_1d(ctx_ggml, GGML_TYPE_F32, (int64_t) vec.size());
        ggml_format_name(t, "direction.%d", il);
        t->data = owned_storage.back().data();
        gguf_add_tensor(ctx_gguf, t);
    }

    const bool ok = gguf_write_to_file(ctx_gguf, path.c_str(), false);
    gguf_free(ctx_gguf);
    ggml_free(ctx_ggml);
    return ok;
}

static void load_existing_gguf_bank(
    const fs::path & dir_path,
    std::map<std::string, std::map<int, Vec>> & out_scaled,
    std::map<std::string, std::map<int, Vec>> & out_units,
    std::map<std::string, std::map<int, double>> & out_scales,
    std::map<std::string, loaded_cvec_meta> & out_metas) {
    if (!fs::exists(dir_path) || !fs::is_directory(dir_path)) return;
    for (const auto & entry : fs::directory_iterator(dir_path)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".gguf") continue;
        std::string stem = entry.path().stem().string();
        if (stem.rfind("sense_", 0) != 0) continue;
        std::string sense_name = stem.substr(6);
        std::map<int, Vec> layers;
        loaded_cvec_meta meta;
        if (!load_cvec_gguf(entry.path().string(), layers, &meta)) continue;
        if (!meta.sense_name.empty()) sense_name = meta.sense_name;

        std::map<int, Vec> units;
        std::map<int, double> scales;
        for (const auto & [il, v] : layers) {
            scales[il] = norm_f(v);
            units[il] = unit_f(v);
        }
        out_scaled[sense_name] = std::move(layers);
        out_units[sense_name] = std::move(units);
        out_scales[sense_name] = std::move(scales);
        out_metas[sense_name] = std::move(meta);
    }
}

// ---------------------------------------------------------------------------
// Vector Algebra (`--combine "out = 0.8*a + 0.5*b - 0.3*c"`)
// ---------------------------------------------------------------------------

struct combine_expr {
    std::string out_name;
    std::vector<std::pair<double, std::string>> terms; // (weight, sense_name)
};

static bool parse_combine_expr(const std::string & spec, combine_expr & out, std::string & err) {
    const size_t eq = spec.find('=');
    if (eq == std::string::npos) {
        err = "Expected format: 'out_name = 0.8*sense_a + 0.5*sense_b - 0.3*sense_c'";
        return false;
    }
    out.out_name = sanitize_id(trim_str(spec.substr(0, eq)));
    std::string rhs = trim_str(spec.substr(eq + 1));
    if (out.out_name.empty() || rhs.empty()) {
        err = "Empty left-hand or right-hand side in --combine";
        return false;
    }

    size_t i = 0;
    while (i < rhs.size()) {
        while (i < rhs.size() && std::isspace((unsigned char) rhs[i])) ++i;
        if (i >= rhs.size()) break;

        double sign = 1.0;
        if (rhs[i] == '+') {
            ++i;
        } else if (rhs[i] == '-') {
            sign = -1.0;
            ++i;
        }
        while (i < rhs.size() && std::isspace((unsigned char) rhs[i])) ++i;

        size_t start = i;
        while (i < rhs.size() && rhs[i] != '+' && rhs[i] != '-') ++i;
        std::string term = trim_str(rhs.substr(start, i - start));
        if (term.empty()) continue;

        double weight = 1.0;
        std::string name = term;
        const size_t star = term.find('*');
        if (star != std::string::npos) {
            try {
                weight = std::stod(trim_str(term.substr(0, star)));
            } catch (...) {
                err = "Invalid weight in term: " + term;
                return false;
            }
            name = sanitize_id(trim_str(term.substr(star + 1)));
        } else {
            name = sanitize_id(term);
        }
        if (name.empty()) {
            err = "Missing sense name in term: " + term;
            return false;
        }
        out.terms.push_back({sign * weight, name});
    }

    if (out.terms.empty()) {
        err = "No terms parsed in --combine";
        return false;
    }
    return true;
}

static bool eval_combine_expr(
    const combine_expr & expr,
    const std::map<std::string, std::map<int, Vec>> & bank,
    std::map<int, Vec> & out_layers,
    std::string & err) {
    out_layers.clear();
    std::set<int> all_layers;
    size_t n_embd = 0;

    for (const auto & [_, name] : expr.terms) {
        auto it = bank.find(name);
        if (it == bank.end() || it->second.empty()) {
            err = "Sense '" + name + "' not found in loaded GGUF bank";
            return false;
        }
        for (const auto & [il, v] : it->second) {
            if (n_embd == 0) n_embd = v.size();
            else if (v.size() != n_embd) {
                err = "n_embd mismatch in sense '" + name + "'";
                return false;
            }
            all_layers.insert(il);
        }
    }

    for (int il : all_layers) {
        Vec acc(n_embd, 0.0f);
        for (const auto & [w, name] : expr.terms) {
            const auto & layers = bank.at(name);
            auto it = layers.find(il);
            if (it == layers.end()) continue;
            for (size_t c = 0; c < n_embd; ++c) {
                acc[c] += (float) (w * (double) it->second[c]);
            }
        }
        out_layers[il] = std::move(acc);
    }
    return !out_layers.empty();
}

// ---------------------------------------------------------------------------
// Live HTTP push into sensory_payload.dll (`--push http://127.0.0.1:7777`)
// ---------------------------------------------------------------------------

static bool push_sense_to_bridge(
    const std::string & bridge_url,
    const std::string & sense_name,
    const std::string & gguf_path,
    std::pair<int, int> band) {
    std::string url = bridge_url;
    if (url.rfind("http://", 0) == 0) url = url.substr(7);
    else if (url.rfind("https://", 0) == 0) url = url.substr(8);
    const size_t slash = url.find('/');
    if (slash != std::string::npos) url = url.substr(0, slash);

    std::string host = url;
    int port = 7777;
    const size_t colon = url.rfind(':');
    if (colon != std::string::npos) {
        host = url.substr(0, colon);
        try {
            port = std::stoi(url.substr(colon + 1));
        } catch (...) {
            port = 7777;
        }
    }

    httplib::Client cli(host, port);
    cli.set_connection_timeout(3);
    cli.set_read_timeout(10);

    json payload = {
        {"name", sense_name},
        {"gguf_path", gguf_path},
    };
    if (band.first > 0) payload["il_start"] = band.first;
    if (band.second > 0) payload["il_end"] = band.second;

    auto res = cli.Post("/load", payload.dump(), "application/json");
    if (!res) {
        fprintf(stderr, "      [Push FAILED] Could not connect to http://%s:%d/load\n", host.c_str(), port);
        return false;
    }
    printf("      [Push HTTP %d] %s\n", res->status, res->body.c_str());
    return res->status >= 200 && res->status < 300;
}

// ---------------------------------------------------------------------------
// Eval callback & prefix-shared batched harvesting
// ---------------------------------------------------------------------------

struct capture_span {
    int tok_start = 0;
    int tok_end = 0;
    bool last_only = true;
};

struct harvest_cb_state {
    int n_embd = 0;
    int n_layer = 0;
    std::vector<capture_span> spans;
    std::vector<std::vector<Vec>> captured;
    std::vector<std::vector<double>> norms;

    void prepare(size_t n_samples) {
        captured.assign(n_samples, std::vector<Vec>(n_layer));
        norms.assign(n_samples, std::vector<double>(n_layer, 0.0));
    }
};

static bool harvest_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<harvest_cb_state *>(user_data);
    if (!st || !t) return false;
    if (strncmp(t->name, "l_out-", 6) != 0) return false;
    const int il = atoi(t->name + 6);
    if (il < 0 || il >= st->n_layer) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != st->n_embd || t->ne[1] <= 0) return true;

    const int n_tokens = (int) t->ne[1];
    const size_t row_bytes = (size_t) st->n_embd * sizeof(float);
    const size_t stride = t->nb[1] >= row_bytes ? t->nb[1] : row_bytes;

    std::vector<float> buf((size_t) n_tokens * (size_t) st->n_embd);
    if (stride == row_bytes) {
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
    } else {
        for (int r = 0; r < n_tokens; ++r) {
            ggml_backend_tensor_get(t, buf.data() + (size_t) r * st->n_embd, (size_t) r * stride, row_bytes);
        }
    }

    for (size_t s = 0; s < st->spans.size(); ++s) {
        const auto & sp = st->spans[s];
        const int a = std::clamp(sp.tok_start, 0, n_tokens - 1);
        const int b = std::clamp(sp.tok_end, a + 1, n_tokens);
        const int span_len = b - a;

        double norm_sum = 0.0;
        for (int r = a; r < b; ++r) {
            const float * row = buf.data() + (size_t) r * st->n_embd;
            double sq = 0.0;
            for (int c = 0; c < st->n_embd; ++c) sq += (double) row[c] * (double) row[c];
            norm_sum += std::sqrt(sq);
        }
        st->norms[s][il] = norm_sum / (double) span_len;

        Vec pooled(st->n_embd, 0.0f);
        if (sp.last_only || span_len == 1) {
            const float * row = buf.data() + (size_t) (b - 1) * st->n_embd;
            std::memcpy(pooled.data(), row, row_bytes);
        } else {
            double w_sum = 0.0;
            for (int r = 0; r < span_len; ++r) {
                const double w = 0.5 + 0.5 * ((double) r / (double) std::max(1, span_len - 1));
                const float * row = buf.data() + (size_t) (a + r) * st->n_embd;
                for (int c = 0; c < st->n_embd; ++c) {
                    pooled[c] += (float) (w * (double) row[c]);
                }
                w_sum += w;
            }
            for (float & v : pooled) v = (float) ((double) v / w_sum);
        }
        st->captured[s][il] = std::move(pooled);
    }

    return true;
}

static std::vector<llama_token> tokenize_exact(const llama_vocab * vocab, const std::string & text, bool add_bos, bool parse_special) {
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, add_bos, parse_special);
    if (n == 0) return {};
    if (n < 0) n = -n;
    std::vector<llama_token> toks(n);
    const int32_t got = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), toks.data(), n, add_bos, parse_special);
    if (got < 0) return {};
    toks.resize(got);
    return toks;
}

static std::string make_prefix_str(const std::string & tmpl, const std::string & user_msg, bool inside_thought = false) {
    if (tmpl == "gemma4") {
        std::string s = "<start_of_turn>user\n" + user_msg + "<end_of_turn>\n<start_of_turn>model\n<|channel>thought\n";
        if (!inside_thought) s += "<channel|>";
        return s;
    }
    if (tmpl == "gemma4_bare") {
        return inside_thought
            ? "<start_of_turn>model\n<|channel>thought\n"
            : "<start_of_turn>model\n<|channel>thought\n<channel|>";
    }
    return "";
}

static bool eval_prefix_shared_batch(
    llama_context * ctx,
    harvest_cb_state & cb_state,
    const std::vector<llama_token> & prefix_toks,
    const std::vector<std::vector<llama_token>> & bodies,
    const std::vector<std::vector<llama_token>> & stems,
    bool pool_stem,
    std::vector<std::vector<Vec>> & out_acts,
    std::vector<std::vector<double>> & out_norms) {
    const size_t n_total = bodies.size();
    out_acts.resize(n_total);
    out_norms.resize(n_total);

    const uint32_t max_seqs = llama_n_seq_max(ctx);
    const uint32_t max_ubatch = llama_n_ubatch(ctx);
    llama_memory_t mem = llama_get_memory(ctx);

    size_t offset = 0;
    while (offset < n_total) {
        std::vector<size_t> group;
        size_t tok_budget = 0;
        while (offset + group.size() < n_total && group.size() < max_seqs) {
            const size_t idx = offset + group.size();
            const size_t len = bodies[idx].size() + (pool_stem ? stems[idx].size() : 0);
            if (!group.empty() && tok_budget + len > max_ubatch) break;
            group.push_back(idx);
            tok_budget += len;
        }

        llama_memory_clear(mem, true);
        llama_set_eval_callback(ctx, nullptr, nullptr);

        if (!prefix_toks.empty()) {
            llama_batch_ext_ptr b_pref(llama_batch_ext_init(ctx));
            for (size_t i = 0; i < prefix_toks.size(); ++i) {
                const int32_t bi = llama_batch_ext_add_token(b_pref.get(), 0, prefix_toks[i]);
                const llama_pos p = (llama_pos) i;
                llama_batch_ext_set_pos(b_pref.get(), bi, &p);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b_pref.get()) != 0) return false;
            llama_synchronize(ctx);

            for (size_t s = 1; s < group.size(); ++s) {
                llama_memory_seq_cp(mem, 0, (llama_seq_id) s, -1, -1);
            }
        }

        cb_state.spans.clear();
        cb_state.prepare(group.size());

        llama_batch_ext_ptr b_comp(llama_batch_ext_init(ctx));
        int cur_ubatch_tok = 0;
        for (size_t s = 0; s < group.size(); ++s) {
            const size_t idx = group[s];
            const auto & body = bodies[idx];
            const auto & stem = stems[idx];
            llama_pos pos = (llama_pos) prefix_toks.size();

            const int body_start = cur_ubatch_tok;
            for (llama_token tok : body) {
                const int32_t bi = llama_batch_ext_add_token(b_comp.get(), (llama_seq_id) s, tok);
                llama_batch_ext_set_pos(b_comp.get(), bi, &pos);
                ++pos;
                ++cur_ubatch_tok;
            }
            const int body_end = cur_ubatch_tok;

            if (pool_stem && !stem.empty()) {
                const int stem_start = cur_ubatch_tok;
                for (llama_token tok : stem) {
                    const int32_t bi = llama_batch_ext_add_token(b_comp.get(), (llama_seq_id) s, tok);
                    llama_batch_ext_set_pos(b_comp.get(), bi, &pos);
                    ++pos;
                    ++cur_ubatch_tok;
                }
                cb_state.spans.push_back({stem_start, cur_ubatch_tok, false});
            } else {
                const int end_adj = (body_end - body_start > 2) ? (body_end - 1) : body_end;
                cb_state.spans.push_back({body_start, end_adj, false});
            }
        }

        llama_set_eval_callback(ctx, harvest_eval_cb, &cb_state);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b_comp.get()) != 0) {
            llama_set_eval_callback(ctx, nullptr, nullptr);
            return false;
        }
        llama_synchronize(ctx);
        llama_set_eval_callback(ctx, nullptr, nullptr);

        for (size_t s = 0; s < group.size(); ++s) {
            out_acts[group[s]] = std::move(cb_state.captured[s]);
            out_norms[group[s]] = std::move(cb_state.norms[s]);
        }
        offset += group.size();
    }

    return true;
}

// RepE state-conditioned batch evaluation: each sample has its own state prefix in the user turn,
// followed by an IDENTICAL neutral assistant continuation; only the continuation tokens are pooled.
static bool eval_state_framed_batch(
    llama_context * ctx,
    harvest_cb_state & cb_state,
    const std::vector<std::vector<llama_token>> & prefixes,
    const std::vector<std::vector<llama_token>> & continuations,
    std::vector<std::vector<Vec>> & out_acts,
    std::vector<std::vector<double>> & out_norms) {
    const size_t n_total = std::min(prefixes.size(), continuations.size());
    out_acts.resize(n_total);
    out_norms.resize(n_total);

    const uint32_t max_seqs = llama_n_seq_max(ctx);
    const uint32_t max_ubatch = llama_n_ubatch(ctx);
    llama_memory_t mem = llama_get_memory(ctx);

    size_t offset = 0;
    while (offset < n_total) {
        std::vector<size_t> group;
        size_t tok_budget = 0;
        while (offset + group.size() < n_total && group.size() < max_seqs) {
            const size_t idx = offset + group.size();
            const size_t len = prefixes[idx].size() + continuations[idx].size();
            if (!group.empty() && tok_budget + len > max_ubatch) break;
            group.push_back(idx);
            tok_budget += len;
        }

        llama_memory_clear(mem, true);
        cb_state.spans.clear();
        cb_state.prepare(group.size());

        llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
        int cur_ubatch_tok = 0;
        for (size_t s = 0; s < group.size(); ++s) {
            const size_t idx = group[s];
            llama_pos pos = 0;
            for (llama_token tok : prefixes[idx]) {
                const int32_t bi = llama_batch_ext_add_token(batch.get(), (llama_seq_id) s, tok);
                llama_batch_ext_set_pos(batch.get(), bi, &pos);
                ++pos;
                ++cur_ubatch_tok;
            }
            const int cont_start = cur_ubatch_tok;
            for (llama_token tok : continuations[idx]) {
                const int32_t bi = llama_batch_ext_add_token(batch.get(), (llama_seq_id) s, tok);
                llama_batch_ext_set_pos(batch.get(), bi, &pos);
                ++pos;
                ++cur_ubatch_tok;
            }
            const int cont_end = (cur_ubatch_tok - cont_start > 2) ? (cur_ubatch_tok - 1) : cur_ubatch_tok;
            cb_state.spans.push_back({cont_start, cont_end, false});
        }

        llama_set_eval_callback(ctx, harvest_eval_cb, &cb_state);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            llama_set_eval_callback(ctx, nullptr, nullptr);
            return false;
        }
        llama_synchronize(ctx);
        llama_set_eval_callback(ctx, nullptr, nullptr);

        for (size_t s = 0; s < group.size(); ++s) {
            out_acts[group[s]] = std::move(cb_state.captured[s]);
            out_norms[group[s]] = std::move(cb_state.norms[s]);
        }
        offset += group.size();
    }

    return true;
}

// ---------------------------------------------------------------------------
// Text generation helper (used by `--on-policy` and `--new-sense` auto-pairs)
// ---------------------------------------------------------------------------

static std::string generate_text(
    llama_context * ctx,
    const llama_vocab * vocab,
    const std::string & prompt,
    int max_tokens,
    float temp,
    uint32_t seed) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_set_eval_callback(ctx, nullptr, nullptr);

    auto toks = tokenize_exact(vocab, prompt, true, true);
    if (toks.empty()) return "";

    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t bi = llama_batch_ext_add_token(batch.get(), 0, toks[i]);
        const llama_pos p = (llama_pos) i;
        llama_batch_ext_set_pos(batch.get(), bi, &p);
        if (i + 1 == toks.size()) {
            llama_batch_ext_set_output_logits(batch.get(), bi, true);
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return "";
    llama_synchronize(ctx);

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.92f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed));

    std::string generated;
    llama_pos pos = (llama_pos) toks.size();
    for (int step = 0; step < max_tokens; ++step) {
        const llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;
        char piece[128];
        const int n_ch = llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, false);
        if (n_ch > 0) generated.append(piece, n_ch);
        if (generated.find("<end_of_turn>") != std::string::npos) {
            generated = generated.substr(0, generated.find("<end_of_turn>"));
            break;
        }

        llama_batch_ext_clear(batch.get());
        const int32_t bi = llama_batch_ext_add_token(batch.get(), 0, tok);
        llama_batch_ext_set_pos(batch.get(), bi, &pos);
        llama_batch_ext_set_output_logits(batch.get(), bi, true);
        ++pos;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) break;
        llama_synchronize(ctx);
    }

    llama_sampler_free(smpl);
    return trim_str(generated);
}

static std::string normalize_ascii_words(const std::string & sentence, int * out_word_count = nullptr) {
    std::string lower = " ";
    lower.reserve(sentence.size() + 2);
    int words = 0;
    bool in_word = false;
    for (unsigned char c : sentence) {
        if (std::isalnum(c)) {
            lower.push_back((char) std::tolower(c));
            if (!in_word) {
                ++words;
                in_word = true;
            }
        } else {
            if (!lower.empty() && lower.back() != ' ') lower.push_back(' ');
            in_word = false;
        }
    }
    if (!lower.empty() && lower.back() != ' ') lower.push_back(' ');
    if (out_word_count) *out_word_count = words;
    return lower;
}

// Detect "pink elephant" negation or target-concept leakage in negative sentences
static bool has_negation_or_leak(
    const std::string & sentence,
    const std::vector<std::string> & probe_words,
    const std::string & sense_name) {
    const std::string lower = normalize_ascii_words(sentence);

    static const std::vector<std::string> banned = {
        " no ", " not ", " without ", " zero ", " none ", " never ", " nothing ",
        " absent ", " absence ", " free of ", " lack ", " lacking ", " devoid ",
        " untouched ", " unbothered ", " undisturbed ", " neither ", " nor ",
    };
    for (const auto & b : banned) {
        if (lower.find(b) != std::string::npos) return true;
    }
    for (const auto & pw : probe_words) {
        if (pw.size() < 3) continue;
        std::string needle = " " + sanitize_id(pw) + " ";
        if (lower.find(needle) != std::string::npos) return true;
    }
    if (sense_name.size() >= 4 && lower.find(" " + sense_name + " ") != std::string::npos) {
        return true;
    }
    return false;
}

// Detect purple prose, similes/abstract comparisons, and vague euphemisms in positive sentences
static bool has_purple_prose_or_metaphor(const std::string & sentence) {
    int word_count = 0;
    const std::string lower = normalize_ascii_words(sentence, &word_count);
    if (word_count < 3 || word_count > 26) {
        return true;
    }

    static const std::vector<std::string> similes_and_euphemisms = {
        " like a ", " like an ", " as if ", " as though ", " akin to ",
        " reminiscent of ", " reminds me of ", " resembles ", " comparable to ",
        " almost like ", " feels like ", " felt like ", " metaphor ", " poetic ",
        " poetry ", " symbolic ", " ineffable ", " indescribable ", " unspoken ",
        " unspeakable ", " subtle hint ", " gentle reminder ", " quiet reminder ",
        " delicate reminder ", " strange feeling ", " curious sensation ",
        " mysterious ", " elusive ", " intangible ", " otherworldly ",
        " somehow ", " almost imperceptible ", " unadulterated "
    };
    for (const auto & p : similes_and_euphemisms) {
        if (lower.find(p) != std::string::npos) return true;
    }

    static const std::vector<std::string> purple_cliches = {
        " symphony ", " tapestry ", " kaleidoscope ", " ethereal ", " luminous ",
        " velvet ", " gossamer ", " cascade ", " cascading ", " crescendo ",
        " whispers ", " whispering ", " whispered ", " dances ", " dancing ",
        " embrace ", " embracing ", " veil ", " tendrils ", " phantom ",
        " ghostly ", " alchemy ", " resonance ", " resonating ", " shimmering ",
        " glistening ", " iridescent ", " effervescent ", " chorus ", " melody ",
        " lullaby ", " sonnet ", " odyssey ", " labyrinth ", " abyss ",
        " cosmos ", " celestial ", " divine ", " mystical ", " enchanted ",
        " intoxicating ", " mesmerizing ", " electric current ", " liquid fire ",
        " blanket of ", " ocean of ", " sea of ", " river of ", " storm of ",
        " waves of ", " flood of ", " cathedral ", " sanctuary ", " sentinel ",
        " halo ", " elixir ", " twilight ", " cadence ", " solace ", " white-knuckle",
        " heart-stopping", " spine-tingling", " hair-raising", " goosebumps",
    };
    for (const auto & c : purple_cliches) {
        if (lower.find(c) != std::string::npos) return true;
    }

    return false;
}

// Self-bootstrap domain-matched positive cues + clean zero-negation negatives + probe_words
static bool bootstrap_sense_pairs(
    llama_context * ctx,
    const llama_vocab * vocab,
    const std::string & tmpl,
    const std::string & sense_name,
    sense_dataset & ds,
    int target_pairs,
    const std::string & style,
    bool filter_purple_prose,
    const fs::path & save_path,
    uint32_t seed_offset = 0) {
    printf("[*] Self-bootstrapping %d contrastive pairs for '%s' (style=%s: %s)...\n",
           target_pairs, sense_name.c_str(), style.c_str(), ds.description.c_str());

    std::vector<std::string> clean_pos;
    std::vector<std::string> clean_neg;
    std::set<std::string> seen_pos;
    int rejected_purple = 0;
    int replaced_neg = 0;

    for (int attempt = 0; attempt < 4 && (int) clean_pos.size() < target_pairs; ++attempt) {
        const int need = target_pairs - (int) clean_pos.size();
        const int ask_n = std::min(target_pairs, need + (attempt > 0 ? 4 : 0));

        const std::string pos_rule = (style == "description")
            ? ("- \"positive\": array of " + std::to_string(ask_n) +
               " plain, direct 1-sentence first-person descriptions (6 to 20 words each) of experiencing '" + sense_name + "' right now. "
               "Match the exact domain of the description: for cognitive/mental states (doubt, confusion, realization, curiosity), write direct thoughts or mental urges - NEVER invent body symptoms (stomach, heart, sweat, trembling, throat) unless explicitly asked for. "
               "For physical/sensory events, write concrete physical details. Vary sentence openings and avoid repeating 'I feel'.\n")
            : ("- \"positive\": array of " + std::to_string(ask_n) +
               " short, abrupt, genuine 1-sentence first-person mid-thought reactions or realizations (6 to 20 words each) as if '" + sense_name + "' just hit you right now mid-sentence. "
               "Match the exact domain of the description:\n"
               "  * If cognitive/mental/emotional (e.g. uncertainty, realization, suspicion): write direct mid-thought interruptions, doubts, or urges to double-check (Example: \"Wait, hold on - I am not sure that figure is right, let me check it again.\"). NEVER invent bodily/panic symptoms like churning stomach, cold sweat, pounding heart, or trembling hands unless explicitly described.\n"
               "  * If physical/sensory (e.g. shock, burn, cold draft, sudden touch): write an immediate startled physical reaction (Example: \"Ow - something sharp just snapped right against my hand!\").\n"
               "  Vary sentence openings across every item and avoid repeating 'I feel'.\n");

        std::string user_req =
            "Output ONLY a valid JSON object (no markdown fences, no commentary) with keys "
            "\"probe_words\", \"positive\", and \"negative\" for the concept '" + sense_name + "': " +
            ds.description + ".\n"
            "Strict rules:\n"
            "- \"probe_words\": array of 8 single lowercase English words directly associated with this exact concept.\n" +
            pos_rule +
            "  CRITICAL for \"positive\": Plain, blunt, natural wording only. NO similes ('like a', 'as if', 'as though'), NO metaphors, NO euphemisms, NO poetic or flowery words (no symphony, tapestry, velvet, waves of, whispers, dance, ethereal, void, etc.).\n"
            "- \"negative\": array of " + std::to_string(ask_n) +
            " ordinary, mundane, matter-of-fact 1-sentence first-person statements of calm everyday moments (reading notes, checking a schedule, sitting at a desk). "
            "CRITICAL: NEVER use negation words (no, not, without, zero, nothing, never, absent, free of) and NEVER mention the target concept or its opposite in \"negative\".\n";

        if (attempt > 0) {
            user_req += "Note: Previous lines had metaphors, similes, or flowery phrasing. Write blunt, literal, everyday sentences only.\n";
        }
        user_req += "Start immediately with '{'.";

        const std::string prompt = make_prefix_str(tmpl, user_req, false) + "{";
        std::string raw = "{" + generate_text(ctx, vocab, prompt, std::max(900, ask_n * 54), 0.65f, 4200u + seed_offset + attempt);
        const size_t first_brace = raw.find('{');
        const size_t last_brace = raw.rfind('}');
        if (first_brace == std::string::npos || last_brace == std::string::npos || last_brace <= first_brace) {
            continue;
        }

        try {
            json j = json::parse(raw.substr(first_brace, last_brace - first_brace + 1));
            if (j.contains("probe_words") && j["probe_words"].is_array() && ds.probe_words.empty()) {
                ds.probe_words = j["probe_words"].get<std::vector<std::string>>();
            }
            if (!j.contains("positive") || !j["positive"].is_array()) {
                continue;
            }
            auto pos = j["positive"].get<std::vector<std::string>>();
            std::vector<std::string> neg;
            if (j.contains("negative") && j["negative"].is_array()) {
                neg = j["negative"].get<std::vector<std::string>>();
            }

            for (size_t i = 0; i < pos.size() && (int) clean_pos.size() < target_pairs; ++i) {
                std::string p = trim_str(pos[i]);
                if (p.empty()) continue;
                if (filter_purple_prose && has_purple_prose_or_metaphor(p)) {
                    ++rejected_purple;
                    continue;
                }
                const std::string key = normalize_ascii_words(p);
                if (!seen_pos.insert(key).second) continue;

                clean_pos.push_back(std::move(p));
                std::string n = (i < neg.size()) ? trim_str(neg[i]) : "";
                if (n.empty() || has_negation_or_leak(n, ds.probe_words, sense_name)) {
                    n = DEFAULT_NEUTRAL_BASELINES[(clean_pos.size() - 1) % DEFAULT_NEUTRAL_BASELINES.size()];
                    ++replaced_neg;
                }
                clean_neg.push_back(std::move(n));
            }
        } catch (...) {
            // retry with a different seed
        }
    }

    if (clean_pos.size() >= 4) {
        ds.positive = std::move(clean_pos);
        ds.negative = std::move(clean_neg);
        fs::create_directories(save_path.parent_path());
        std::ofstream sf(save_path);
        sf << serialize_sense_json(sense_name, ds).dump(2) << "\n";
        printf("[+] Bootstrapped %zu pairs (rejected %d purple/metaphor positives, sanitized %d negated/leaked negatives) -> %s\n",
               ds.positive.size(), rejected_purple, replaced_neg, save_path.string().c_str());
        return true;
    }

    fprintf(stderr, "[!] Warning: JSON pair bootstrap failed for '%s'; falling back to on-policy rollouts.\n",
            sense_name.c_str());
    return false;
}

enum review_action {
    REVIEW_CONTINUE = 0,
    REVIEW_REGEN = 1,
    REVIEW_SKIP = 2,
    REVIEW_QUIT = 3,
};

static review_action review_bootstrapped_pairs(
    const std::string & sense_name,
    sense_dataset & ds,
    const fs::path & save_path) {
    const fs::path abs_path = fs::absolute(save_path);

    printf("\n==============================================================================================\n");
    printf(" REVIEW BOOTSTRAPPED PAIRS: '%s'\n", sense_name.c_str());
    printf(" File: %s\n", abs_path.string().c_str());
    printf("==============================================================================================\n");
    if (!ds.probe_words.empty()) {
        printf("  probe_words: ");
        for (size_t i = 0; i < ds.probe_words.size(); ++i) {
            printf("%s%s", i > 0 ? ", " : "", ds.probe_words[i].c_str());
        }
        printf("\n");
    }
    printf("\n  [+] Positives (%zu):\n", ds.positive.size());
    for (size_t i = 0; i < ds.positive.size(); ++i) {
        printf("    %2zu. %s\n", i + 1, ds.positive[i].c_str());
    }
    printf("\n  [-] Negatives (%zu):\n", ds.negative.size());
    for (size_t i = 0; i < ds.negative.size(); ++i) {
        printf("    %2zu. %s\n", i + 1, ds.negative[i].c_str());
    }
    printf("\n");

    while (true) {
        printf("[?] Edit '%s' if needed, then press [Enter]=continue (reloads JSON) | [r]=regenerate | [s]=skip | [q]=quit: ",
               abs_path.string().c_str());
        fflush(stdout);

        std::string line;
        if (!std::getline(std::cin, line)) {
            printf("\n[*] stdin closed; continuing with saved pairs.\n");
            return REVIEW_CONTINUE;
        }
        std::string cmd = trim_str(line);
        for (char & ch : cmd) ch = (char) std::tolower((unsigned char) ch);

        if (cmd == "r" || cmd == "regen" || cmd == "regenerate") {
            ds.positive.clear();
            ds.negative.clear();
            ds.probe_words.clear();
            return REVIEW_REGEN;
        }
        if (cmd == "s" || cmd == "skip") {
            return REVIEW_SKIP;
        }
        if (cmd == "q" || cmd == "quit") {
            return REVIEW_QUIT;
        }
        if (!cmd.empty() && cmd != "c" && cmd != "y" && cmd != "continue") {
            printf("[!] Unknown option '%s'. Use Enter, r, s, or q.\n", cmd.c_str());
            continue;
        }

        // Reload JSON from disk so any manual edits take effect
        std::ifstream rf(abs_path);
        if (!rf) {
            fprintf(stderr, "[!] Could not reopen '%s' (fix path/file and press Enter, or 's' to skip).\n",
                    abs_path.string().c_str());
            continue;
        }
        try {
            json j;
            rf >> j;
            sense_dataset edited = parse_sense_json(j);
            if (edited.positive.empty()) {
                fprintf(stderr, "[!] Reloaded JSON has no 'positive' entries; fix and press Enter again.\n");
                continue;
            }
            if (edited.description.empty()) edited.description = ds.description;
            if (edited.system_hint.empty()) edited.system_hint = ds.system_hint;
            if (edited.negative.empty()) {
                edited.negative.resize(edited.positive.size());
                for (size_t i = 0; i < edited.positive.size(); ++i) {
                    edited.negative[i] = DEFAULT_NEUTRAL_BASELINES[i % DEFAULT_NEUTRAL_BASELINES.size()];
                }
            }
            ds = std::move(edited);
            printf("[+] Reloaded %zu positive / %zu negative pairs from %s\n",
                   ds.positive.size(), ds.negative.size(), abs_path.string().c_str());
            return REVIEW_CONTINUE;
        } catch (const std::exception & e) {
            fprintf(stderr, "[!] JSON parse error in '%s': %s\n    Fix the file and press Enter again.\n",
                    abs_path.string().c_str(), e.what());
        }
    }
}

// ---------------------------------------------------------------------------
// Closed-loop causal validation & per-layer alpha optimization
// ---------------------------------------------------------------------------

struct logit_dist {
    std::vector<float> probs;
    std::vector<float> log_probs;
};

static logit_dist softmax_logits(const float * logits, int n_vocab) {
    float max_l = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum_exp = 0.0;
    logit_dist out;
    out.probs.resize(n_vocab);
    out.log_probs.resize(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        const double e = std::exp((double) (logits[i] - max_l));
        out.probs[i] = (float) e;
        sum_exp += e;
    }
    const double log_z = std::log(sum_exp + 1e-12);
    for (int i = 0; i < n_vocab; ++i) {
        out.probs[i] = (float) ((double) out.probs[i] / (sum_exp + 1e-12));
        out.log_probs[i] = (float) ((double) (logits[i] - max_l) - log_z);
    }
    return out;
}

static double kl_divergence(const logit_dist & base, const logit_dist & steered) {
    double kl = 0.0;
    const size_t n = base.probs.size();
    for (size_t i = 0; i < n; ++i) {
        const double p = base.probs[i];
        if (p > 1e-9) {
            kl += p * ((double) base.log_probs[i] - (double) steered.log_probs[i]);
        }
    }
    return std::max(0.0, kl);
}

static bool eval_next_token_dist(
    llama_context * ctx,
    const std::vector<llama_token> & toks,
    int n_vocab,
    logit_dist & out) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t bi = llama_batch_ext_add_token(batch.get(), 0, toks[i]);
        const llama_pos p = (llama_pos) i;
        llama_batch_ext_set_pos(batch.get(), bi, &p);
        if (i + 1 == toks.size()) llama_batch_ext_set_output_logits(batch.get(), bi, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) return false;
    llama_synchronize(ctx);
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) return false;
    out = softmax_logits(logits, n_vocab);
    return true;
}

static void optimize_causal_weights(
    llama_context * ctx,
    const llama_vocab * vocab,
    const std::string & tmpl,
    const std::vector<std::string> & probe_words,
    int il_start,
    int il_end,
    int n_embd,
    std::map<int, Vec> & layer_vecs,
    std::vector<layer_audit> & audits,
    llama_cvec_mode cvec_mode,
    double kl_weight,
    double thought_weight,
    int opt_passes) {
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::set<llama_token> target_toks;
    for (const auto & w : probe_words) {
        for (const std::string & form : {w, " " + w}) {
            auto t = tokenize_exact(vocab, form, false, false);
            if (!t.empty()) target_toks.insert(t[0]);
        }
    }
    if (target_toks.empty()) return;

    std::set<llama_token> thought_toks;
    auto tt = tokenize_exact(vocab, "<|channel>", false, true);
    for (llama_token id : tt) thought_toks.insert(id);

    std::vector<std::vector<llama_token>> probes;
    const std::vector<std::string> stems = {
        "Right now, I notice a sudden ",
        "Pause for a second - I suddenly feel ",
        "Wait, right on my skin there is a ",
    };
    for (size_t i = 0; i < stems.size(); ++i) {
        std::string full = make_prefix_str(tmpl, DEFAULT_USER_PROMPTS[i], false) + stems[i];
        auto toks = tokenize_exact(vocab, full, true, true);
        if (!toks.empty()) probes.push_back(std::move(toks));
    }

    llama_set_adapter_cvec(ctx, nullptr, 0, n_embd, -1, -1);
    llama_set_adapter_cvec_mode(ctx, cvec_mode);

    std::vector<logit_dist> base_dists(probes.size());
    for (size_t i = 0; i < probes.size(); ++i) {
        if (!eval_next_token_dist(ctx, probes[i], n_vocab, base_dists[i])) return;
    }

    auto score_alphas = [&](const std::map<int, double> & alphas) -> std::tuple<double, double, double, double> {
        std::vector<float> buf((size_t) il_end * (size_t) n_embd, 0.0f);
        for (int il = il_start; il <= il_end; ++il) {
            auto it = layer_vecs.find(il);
            auto ait = alphas.find(il);
            if (it == layer_vecs.end() || ait == alphas.end()) continue;
            const float a = (float) ait->second;
            float * dst = buf.data() + (size_t) (il - 1) * n_embd;
            for (int c = 0; c < n_embd; ++c) dst[c] = a * it->second[c];
        }
        llama_set_adapter_cvec(ctx, buf.data(), buf.size(), n_embd, il_start, il_end);

        double shift_sum = 0.0, kl_sum = 0.0, thought_leak = 0.0;
        for (size_t i = 0; i < probes.size(); ++i) {
            logit_dist sd;
            if (!eval_next_token_dist(ctx, probes[i], n_vocab, sd)) continue;
            double s_gain = 0.0;
            for (llama_token tid : target_toks) {
                if (tid >= 0 && tid < n_vocab) {
                    s_gain += (double) sd.log_probs[tid] - (double) base_dists[i].log_probs[tid];
                }
            }
            shift_sum += s_gain / (double) target_toks.size();
            kl_sum += kl_divergence(base_dists[i], sd);
            for (llama_token tid : thought_toks) {
                if (tid >= 0 && tid < n_vocab) {
                    thought_leak += std::max(0.0, (double) sd.probs[tid] - (double) base_dists[i].probs[tid]);
                }
            }
        }
        const double inv = 1.0 / (double) probes.size();
        const double shift = shift_sum * inv;
        const double kl = kl_sum * inv;
        const double tleak = thought_leak * inv;
        return {shift - kl_weight * kl - thought_weight * tleak, shift, kl, tleak};
    };

    std::map<int, double> alphas;
    for (int il = il_start; il <= il_end; ++il) alphas[il] = 1.0;

    auto [best_obj, best_shift, best_kl, best_tleak] = score_alphas(alphas);
    printf("  [CausalOpt] Baseline (uniform 1.0 across L%d..L%d): obj=%.4f | target_dlogp=%.4f | KL=%.4f | thought_leak=%.5f\n",
           il_start, il_end, best_obj, best_shift, best_kl, best_tleak);

    const std::vector<double> grid = {0.0, 0.5, 1.0, 1.5, 2.0};
    for (int pass = 0; pass < opt_passes; ++pass) {
        bool improved = false;
        for (int il = il_start; il <= il_end; ++il) {
            const double cur_a = alphas[il];
            double best_a = cur_a;
            for (double cand : grid) {
                if (std::abs(cand - cur_a) < 1e-6) continue;
                alphas[il] = cand;
                auto [obj, sh, kl, tl] = score_alphas(alphas);
                if (obj > best_obj + 1e-4) {
                    best_obj = obj;
                    best_shift = sh;
                    best_kl = kl;
                    best_tleak = tl;
                    best_a = cand;
                    improved = true;
                }
            }
            alphas[il] = best_a;
        }
        if (!improved) break;
    }

    printf("  [CausalOpt] Optimized: obj=%.4f | target_dlogp=%.4f | KL=%.4f | thought_leak=%.5f\n",
           best_obj, best_shift, best_kl, best_tleak);
    printf("  [CausalOpt] Per-layer alphas:");
    for (int il = il_start; il <= il_end; ++il) {
        printf(" L%d=%.2f", il, alphas[il]);
        if (layer_vecs.count(il)) layer_vecs[il] = scale_f(layer_vecs[il], alphas[il]);
        for (auto & a : audits) {
            if (a.layer == il) {
                a.causal_weight = alphas[il];
                a.applied_norm = norm_f(layer_vecs[il]);
            }
        }
    }
    printf("\n");

    llama_set_adapter_cvec(ctx, nullptr, 0, n_embd, -1, -1);
}

// ---------------------------------------------------------------------------
// Synthetic self-test (no model required)
// ---------------------------------------------------------------------------

static int run_self_test() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    const int N = 20;
    const int D = 96;
    auto rand_unit = [&]() {
        Vec v(D);
        for (float & x : v) x = dist(rng);
        return unit_f(v);
    };

    const Vec true_a = rand_unit();
    const Vec true_b = rand_unit();
    const Vec true_c = rand_unit();
    const Vec thought = rand_unit();
    const Vec prose = rand_unit();
    const Vec shared = rand_unit();

    Mat pos_a(N, Vec(D)), neg_a(N, Vec(D)), pos_b(N, Vec(D)), neg_b(N, Vec(D)), pos_c(N, Vec(D)), neg_c(N, Vec(D));
    double res_norm = 0.0;
    for (int i = 0; i < N; ++i) {
        Vec base(D);
        for (int c = 0; c < D; ++c) base[c] = 10.0f * dist(rng);
        res_norm += norm_f(base);
        for (int c = 0; c < D; ++c) {
            pos_a[i][c] = base[c] + 3.0f * true_a[c] + 1.5f * thought[c] + 1.4f * prose[c] + 1.5f * shared[c] + 0.5f * dist(rng);
            neg_a[i][c] = base[c] + 0.5f * dist(rng);
            pos_b[i][c] = base[c] + 3.0f * true_b[c] + 1.5f * shared[c] + 0.5f * dist(rng);
            neg_b[i][c] = base[c] + 0.5f * dist(rng);
            pos_c[i][c] = base[c] + 3.0f * true_c[c] + 1.5f * shared[c] + 0.5f * dist(rng);
            neg_c[i][c] = base[c] + 0.5f * dist(rng);
        }
    }
    res_norm /= (double) N;

    for (const std::string & m : {"lda", "diff_mean", "raw_mean"}) {
        Vec scaled, unit_v;
        layer_audit audit;
        compute_and_audit_layer(16, pos_a, neg_a, nullptr, nullptr, &thought, &prose, res_norm, m, "residual", 0.01, scaled, unit_v, audit);
        if (std::abs(dot_f(unit_v, thought)) > 1e-4 || std::abs(dot_f(unit_v, prose)) > 1e-4 ||
            audit.loo_acc < 0.95 || std::abs(norm_f(scaled) - 0.01 * res_norm) > 1e-2) {
            fprintf(stderr, "FAIL: estimator/nuisance-scrub check failed for %s\n", m.c_str());
            return 1;
        }
    }

    if (!has_purple_prose_or_metaphor("A velvet symphony of warmth dances across my arm like golden sunlight.") ||
        !has_purple_prose_or_metaphor("It felt as if an unspoken electricity moved along my skin.") ||
        has_purple_prose_or_metaphor("A warm hand presses flat against my left forearm and heats the skin.")) {
        fprintf(stderr, "FAIL: purple prose filter check failed\n");
        return 1;
    }

    if (!has_negation_or_leak("I sit calmly with no warmth on my skin.", {"warm", "heat"}, "warm_touch") ||
        has_negation_or_leak("I sit at the wooden desk and check the clock.", {"warm", "heat"}, "warm_touch")) {
        fprintf(stderr, "FAIL: negation filter check failed\n");
        return 1;
    }

    Vec sa, ua, sb, ub, sc, uc;
    layer_audit aa, ab, ac;
    compute_and_audit_layer(16, pos_a, neg_a, nullptr, nullptr, &thought, &prose, res_norm, "lda", "residual", 0.01, sa, ua, aa);
    compute_and_audit_layer(16, pos_b, neg_b, nullptr, nullptr, &thought, &prose, res_norm, "lda", "residual", 0.01, sb, ub, ab);
    compute_and_audit_layer(16, pos_c, neg_c, nullptr, nullptr, &thought, &prose, res_norm, "lda", "residual", 0.01, sc, uc, ac);

    // 1. Symmetric Lowdin test
    std::map<std::string, std::map<int, Vec>> units = {{"a", {{16, ua}}}, {"b", {{16, ub}}}};
    std::map<std::string, std::map<int, Vec>> scaled = {{"a", {{16, sa}}}, {"b", {{16, sb}}}};
    std::map<std::string, std::map<int, double>> scales = {{"a", {{16, norm_f(sa)}}}, {"b", {{16, norm_f(sb)}}}};
    lowdin_decorrelate(units, scaled, scales);
    if (std::abs(dot_f(units["a"][16], units["b"][16])) > 1e-5) {
        fprintf(stderr, "FAIL: Lowdin overlap\n");
        return 1;
    }

    // 2. Incremental Gram-Schmidt append test (existing a & b untouched, new c orthogonal to both)
    std::map<std::string, std::map<int, Vec>> new_u = {{"c", {{16, uc}}}};
    std::map<std::string, std::map<int, Vec>> new_s = {{"c", {{16, sc}}}};
    std::map<std::string, std::map<int, double>> new_sc = {{"c", {{16, norm_f(sc)}}}};
    gram_schmidt_append_decorrelate(units, new_u, new_s, new_sc);
    if (std::abs(dot_f(new_u["c"][16], units["a"][16])) > 1e-5 ||
        std::abs(dot_f(new_u["c"][16], units["b"][16])) > 1e-5) {
        fprintf(stderr, "FAIL: Gram-Schmidt append overlap\n");
        return 1;
    }

    // 3. Vector algebra parser & evaluator test
    combine_expr expr;
    std::string err;
    if (!parse_combine_expr("combo = 0.8*a - 0.5*b + c", expr, err)) {
        fprintf(stderr, "FAIL: parse_combine_expr: %s\n", err.c_str());
        return 1;
    }
    std::map<std::string, std::map<int, Vec>> bank = {{"a", units["a"]}, {"b", units["b"]}, {"c", new_u["c"]}};
    std::map<int, Vec> combined;
    if (!eval_combine_expr(expr, bank, combined, err)) {
        fprintf(stderr, "FAIL: eval_combine_expr: %s\n", err.c_str());
        return 1;
    }
    if (std::abs(dot_f(combined[16], units["a"][16]) - 0.8) > 1e-4 ||
        std::abs(dot_f(combined[16], units["b"][16]) + 0.5) > 1e-4 ||
        std::abs(dot_f(combined[16], new_u["c"][16]) - 1.0) > 1e-4) {
        fprintf(stderr, "FAIL: combine projection mismatch\n");
        return 1;
    }

    // 4. GGUF write + read round-trip test
    const fs::path tmp_gguf = fs::temp_directory_path() / "sensory_forge_selftest.gguf";
    if (!export_cvec_gguf(tmp_gguf.string(), "gemma4", "combo", "residual", combined, {12, 20})) {
        fprintf(stderr, "FAIL: export_cvec_gguf\n");
        return 1;
    }
    std::map<int, Vec> reloaded;
    loaded_cvec_meta meta;
    if (!load_cvec_gguf(tmp_gguf.string(), reloaded, &meta) ||
        meta.sense_name != "combo" || meta.rec_il_start != 12 || meta.rec_il_end != 20 ||
        norm_f(sub_f(reloaded[16], combined[16])) > 1e-6) {
        fprintf(stderr, "FAIL: GGUF round-trip mismatch\n");
        return 1;
    }
    std::error_code ec;
    fs::remove(tmp_gguf, ec);

    printf("[SELF-TEST OK] LDA, LOO-CV, thought-scrub, Lowdin, GS-append, --combine, and GGUF round-trip passed!\n");
    return 0;
}

static void print_usage(const char * prog) {
    printf(
        "Usage: %s -m <model.gguf> [options]\n\n"
        "Native C++ extensible sensory control vector harvester & causal optimizer.\n\n"
        "Model & Runtime:\n"
        "  -m, --model <path>            Path to GGUF model (not needed for --dump-defaults / --combine / offline decorrelate)\n"
        "  -ngl <int>                    GPU layers (default: 999)\n"
        "  -ncmoe, --n-cpu-moe <int>     Keep MoE weights of the first N layers on CPU (default: 0)\n"
        "  -cmoe, --cpu-moe              Keep all MoE weights on CPU\n"
        "  -c, --ctx-size <int>          Context size (default: 2048)\n"
        "  -t, --threads <int>           CPU threads (default: 8)\n"
        "  --out-dir <dir>               Output directory (default: ./sensory_vectors)\n\n"
        "Dynamic Sense Library & Bootstrapping:\n"
        "  --senses-dir <dir>            Load all *.json sense definitions from a folder\n"
        "  --custom-json <path>          Load a single or multi-sense JSON file\n"
        "  --dump-defaults <dir>         Export built-in default senses as editable JSON files and exit\n"
        "  --no-defaults                 Do not include built-in default senses\n"
        "  --only <a,b,...>              Harvest only the specified comma-separated sense names\n"
        "  --new-sense \"name: desc\"      Self-bootstrap a new sense from a 1-line description (repeatable)\n"
        "  --auto-pairs <int>            Number of contrastive pairs to bootstrap per --new-sense (default: 20)\n"
        "  --style <mode>                Bootstrapped positive style: reaction (default: abrupt mid-thought reaction) | description\n"
        "  --review-pairs                Pause after bootstrapping to inspect/edit the saved JSON before harvesting\n\n"
        "Harvesting, Calibration & Optimization:\n"
        "  --template <mode>             gemma4 (default) | gemma4_bare | raw\n"
        "  --framing <mode>              pair (default: direct pos vs neg text) | state (RepE calm neutral continuation)\n"
        "  --pool-mode <mode>            content (default) | stem (used in --framing pair)\n"
        "  --method <mode>               lda (default) | diff_mean | raw_mean\n"
        "  --scale-mode <mode>           residual (default) | natural | unit\n"
        "  --residual-frac <float>       Residual norm fraction per strength=1.0 (default: 0.01)\n"
        "  --cache-dir <dir>             Cache directory for thought/prose axes (default: <out-dir>/.forge_cache)\n"
        "  --no-cache                    Disable thought/prose axis caching\n"
        "  --no-thought-scrub            Disable <|channel>thought orthogonal scrubbing\n"
        "  --prose-scrub                 Enable purple-prose/metaphor orthogonal scrubbing (off by default)\n"
        "  --no-prose-filter             Disable purple-prose/simile filtering during --new-sense bootstrapping\n"
        "  --on-policy                   Generate on-policy model rollouts instead of static pairs\n"
        "  --on-policy-tokens <int>      Tokens per on-policy rollout (default: 24)\n"
        "  --causal-opt                  Run closed-loop causal KL + target shift layer optimizer\n"
        "  --causal-mode <mode>          add | norm_preserving (default) | clamped\n"
        "  --causal-kl-weight <float>    KL penalty weight in causal objective (default: 0.5)\n"
        "  --causal-passes <int>         Coordinate ascent passes (default: 2)\n\n"
        "Incremental Bank, Vector Algebra & Live Bridge:\n"
        "  --existing-dir <dir>          Load existing sense_*.gguf files for incremental decorrelation or --combine\n"
        "  --decorrelate-senses          Orthogonalize senses per layer\n"
        "  --decorrelate-mode <mode>     lowdin (re-balance all) | append (Gram-Schmidt new against existing)\n"
        "  --combine \"out = w*a + w*b\"   Synthesize composite GGUF from existing senses (repeatable, no LLM needed)\n"
        "  --push <url>                  Auto POST /load forged/combined GGUFs to sensory_payload (e.g. http://127.0.0.1:7777)\n"
        "  --self-test                   Run pure-math + GGUF self-test without loading a model\n",
        prog);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string out_dir = "./sensory_vectors";
    std::string senses_dir;
    std::string custom_json;
    std::string dump_defaults_dir;
    std::string existing_dir;
    std::string cache_dir;
    std::string push_url;
    std::string tmpl = "gemma4";
    std::string framing = "pair";
    std::string pool_mode = "content";
    std::string method = "lda";
    std::string bootstrap_style = "reaction";
    std::string scale_mode = "residual";
    std::string causal_mode_str = "norm_preserving";
    std::string decorrelate_mode; // empty -> auto (append if existing_dir & harvesting, else lowdin)
    std::set<std::string> only_senses;
    std::vector<std::string> new_sense_specs;
    std::vector<std::string> combine_specs;

    int n_gpu_layers = 999;
    int n_cpu_moe = 0;
    bool cpu_moe = false;
    int n_ctx = 2048;
    int n_threads = 8;
    int auto_pairs = 20;
    double residual_frac = 0.01;
    bool no_defaults = false;
    bool no_cache = false;
    bool no_thought_scrub = false;
    bool prose_scrub = false;
    bool no_prose_filter = false;
    bool review_pairs = false;
    bool decorrelate = false;
    bool on_policy = false;
    int on_policy_tokens = 24;
    bool causal_opt = false;
    double causal_kl_weight = 0.5;
    int causal_passes = 2;
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing value for %s\n", flag);
                exit(1);
            }
            return argv[++i];
        };

        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--self-test") {
            self_test = true;
        } else if (a == "--dump-defaults") {
            dump_defaults_dir = need_val("--dump-defaults");
        } else if (a == "-m" || a == "--model") {
            model_path = need_val(a.c_str());
        } else if (a == "-ngl") {
            n_gpu_layers = std::stoi(need_val("-ngl"));
        } else if (a == "-ncmoe" || a == "--n-cpu-moe") {
            n_cpu_moe = std::stoi(need_val(a.c_str()));
            if (n_cpu_moe < 0) {
                fprintf(stderr, "Invalid -ncmoe value: %d\n", n_cpu_moe);
                return 1;
            }
        } else if (a == "-cmoe" || a == "--cpu-moe") {
            cpu_moe = true;
        } else if (a == "-c" || a == "--ctx-size") {
            n_ctx = std::stoi(need_val(a.c_str()));
        } else if (a == "-t" || a == "--threads") {
            n_threads = std::stoi(need_val(a.c_str()));
        } else if (a == "--out-dir") {
            out_dir = need_val("--out-dir");
        } else if (a == "--senses-dir") {
            senses_dir = need_val("--senses-dir");
        } else if (a == "--custom-json") {
            custom_json = need_val("--custom-json");
        } else if (a == "--existing-dir") {
            existing_dir = need_val("--existing-dir");
        } else if (a == "--cache-dir") {
            cache_dir = need_val("--cache-dir");
        } else if (a == "--no-cache") {
            no_cache = true;
        } else if (a == "--no-defaults") {
            no_defaults = true;
        } else if (a == "--only") {
            std::string list = need_val("--only");
            std::stringstream ss(list);
            std::string item;
            while (std::getline(ss, item, ',')) {
                item = sanitize_id(trim_str(item));
                if (!item.empty()) only_senses.insert(item);
            }
        } else if (a == "--new-sense") {
            new_sense_specs.push_back(need_val("--new-sense"));
        } else if (a == "--auto-pairs") {
            auto_pairs = std::max(4, std::stoi(need_val("--auto-pairs")));
        } else if (a == "--style") {
            bootstrap_style = need_val("--style");
        } else if (a == "--review-pairs") {
            review_pairs = true;
        } else if (a == "--combine") {
            combine_specs.push_back(need_val("--combine"));
        } else if (a == "--push") {
            push_url = need_val("--push");
        } else if (a == "--template") {
            tmpl = need_val("--template");
        } else if (a == "--framing") {
            framing = need_val("--framing");
        } else if (a == "--pool-mode") {
            pool_mode = need_val("--pool-mode");
        } else if (a == "--method") {
            method = need_val("--method");
        } else if (a == "--scale-mode") {
            scale_mode = need_val("--scale-mode");
        } else if (a == "--residual-frac") {
            residual_frac = std::stod(need_val("--residual-frac"));
        } else if (a == "--no-thought-scrub") {
            no_thought_scrub = true;
        } else if (a == "--prose-scrub") {
            prose_scrub = true;
        } else if (a == "--no-prose-scrub") {
            prose_scrub = false;
        } else if (a == "--no-prose-filter") {
            no_prose_filter = true;
        } else if (a == "--decorrelate-senses") {
            decorrelate = true;
        } else if (a == "--decorrelate-mode") {
            decorrelate_mode = need_val("--decorrelate-mode");
            decorrelate = true;
        } else if (a == "--on-policy") {
            on_policy = true;
        } else if (a == "--on-policy-tokens") {
            on_policy_tokens = std::stoi(need_val("--on-policy-tokens"));
        } else if (a == "--causal-opt") {
            causal_opt = true;
        } else if (a == "--causal-mode") {
            causal_mode_str = need_val("--causal-mode");
        } else if (a == "--causal-kl-weight") {
            causal_kl_weight = std::stod(need_val("--causal-kl-weight"));
        } else if (a == "--causal-passes") {
            causal_passes = std::stoi(need_val("--causal-passes"));
        } else if (model_path.empty() && a[0] != '-') {
            model_path = a;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (self_test) return run_self_test();
    if (!dump_defaults_dir.empty()) return dump_default_senses(dump_defaults_dir) ? 0 : 1;

    fs::create_directories(out_dir);

    // Load any existing GGUF bank (from --existing-dir, or --out-dir if running model-free --combine)
    std::map<std::string, std::map<int, Vec>> existing_scaled, existing_units;
    std::map<std::string, std::map<int, double>> existing_scales;
    std::map<std::string, loaded_cvec_meta> existing_metas;
    const std::string bank_src_dir = !existing_dir.empty() ? existing_dir : (model_path.empty() ? out_dir : "");
    if (!bank_src_dir.empty()) {
        load_existing_gguf_bank(bank_src_dir, existing_scaled, existing_units, existing_scales, existing_metas);
        if (!existing_scaled.empty()) {
            printf("[+] Loaded %zu existing sense GGUF(s) from %s\n", existing_scaled.size(), bank_src_dir.c_str());
        }
    }

    // Model-free mode: offline --combine and/or offline Lowdin re-decorrelation of existing GGUFs
    if (model_path.empty()) {
        if (combine_specs.empty() && !decorrelate) {
            print_usage(argv[0]);
            return 1;
        }

        if (decorrelate && existing_units.size() >= 2) {
            printf("[*] Offline Symmetric Lowdin orthogonalization across %zu existing senses...\n", existing_units.size());
            lowdin_decorrelate(existing_units, existing_scaled, existing_scales);
            for (const auto & [name, layers] : existing_scaled) {
                const auto & meta = existing_metas[name];
                const fs::path gguf_path = fs::absolute(fs::path(out_dir) / ("sense_" + name + ".gguf"));
                std::pair<int, int> band = {
                    meta.rec_il_start > 0 ? meta.rec_il_start : layers.begin()->first,
                    meta.rec_il_end > 0 ? meta.rec_il_end : layers.rbegin()->first,
                };
                export_cvec_gguf(gguf_path.string(), meta.model_hint.empty() ? "unknown" : meta.model_hint,
                                 name, meta.scale_mode.empty() ? "residual" : meta.scale_mode, layers, band);
                printf("  [+] Re-balanced: %s\n", gguf_path.string().c_str());
                if (!push_url.empty()) push_sense_to_bridge(push_url, name, gguf_path.string(), band);
            }
        }

        for (const auto & spec : combine_specs) {
            combine_expr expr;
            std::string err;
            if (!parse_combine_expr(spec, expr, err)) {
                fprintf(stderr, "[!] %s\n", err.c_str());
                return 1;
            }
            std::map<int, Vec> combined;
            if (!eval_combine_expr(expr, existing_scaled, combined, err)) {
                fprintf(stderr, "[!] %s\n", err.c_str());
                return 1;
            }
            // Derive arch + union recommended band from referenced source senses
            std::string hint = "unknown";
            int b_lo = INT32_MAX, b_hi = INT32_MIN;
            for (const auto & [_, src_name] : expr.terms) {
                auto mit = existing_metas.find(src_name);
                if (mit != existing_metas.end()) {
                    if (hint == "unknown" && !mit->second.model_hint.empty()) hint = mit->second.model_hint;
                    if (mit->second.rec_il_start > 0) b_lo = std::min(b_lo, mit->second.rec_il_start);
                    if (mit->second.rec_il_end > 0) b_hi = std::max(b_hi, mit->second.rec_il_end);
                }
            }
            if (b_lo > b_hi) {
                b_lo = combined.begin()->first;
                b_hi = combined.rbegin()->first;
            }
            const fs::path gguf_path = fs::absolute(fs::path(out_dir) / ("sense_" + expr.out_name + ".gguf"));
            export_cvec_gguf(gguf_path.string(), hint, expr.out_name, "combined", combined, {b_lo, b_hi});
            printf("  [+] Synthesized composite sense '%s' (%zu layers, band L%d..=L%d) -> %s\n",
                   expr.out_name.c_str(), combined.size(), b_lo, b_hi, gguf_path.string().c_str());
            existing_scaled[expr.out_name] = combined;
            if (!push_url.empty()) push_sense_to_bridge(push_url, expr.out_name, gguf_path.string(), {b_lo, b_hi});
        }
        return 0;
    }

    // Build target sense map
    std::map<std::string, sense_dataset> concepts;
    const bool implicit_no_defaults = !new_sense_specs.empty() && senses_dir.empty() && custom_json.empty() && only_senses.empty();
    if (!no_defaults && !implicit_no_defaults) {
        concepts = default_sensory_concepts();
    }
    if (!senses_dir.empty() && !load_senses_from_dir(senses_dir, concepts)) return 1;
    if (!custom_json.empty() && !load_senses_from_file(custom_json, concepts)) return 1;

    for (const auto & spec : new_sense_specs) {
        const size_t colon = spec.find(':');
        if (colon == std::string::npos) {
            fprintf(stderr, "[!] --new-sense expects 'name: description' (got '%s')\n", spec.c_str());
            return 1;
        }
        std::string name = sanitize_id(trim_str(spec.substr(0, colon)));
        std::string desc = trim_str(spec.substr(colon + 1));
        sense_dataset ds;
        ds.description = desc;
        ds.system_hint = "You suddenly experience " + desc + ". React abruptly and naturally in 1 short sentence.";
        concepts[name] = std::move(ds);
    }

    if (!only_senses.empty()) {
        for (auto it = concepts.begin(); it != concepts.end();) {
            if (!only_senses.count(it->first)) it = concepts.erase(it);
            else ++it;
        }
    }

    if (concepts.empty() && combine_specs.empty()) {
        fprintf(stderr, "[!] No senses selected to harvest. Check --senses-dir / --only / --new-sense.\n");
        return 1;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    std::vector<llama_model_tensor_buft_override> buft_overrides;
    if (cpu_moe) {
        buft_overrides.push_back(llm_ffn_exps_cpu_override());
    } else if (n_cpu_moe > 0) {
        llm_add_n_cpu_ffn_overrides(n_cpu_moe, LLM_FFN_EXPS_REGEX, buft_overrides);
    }
    if (!buft_overrides.empty()) {
        buft_overrides.push_back({nullptr, nullptr});
        mparams.tensor_buft_overrides = buft_overrides.data();
    }

    printf("[*] Loading model: %s\n", model_path.c_str());
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        fprintf(stderr, "[!] Failed to load model: %s\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_embd = llama_model_n_embd(model);
    const int n_layer = llama_model_n_layer(model);

    char arch_buf[128] = "unknown";
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
    const std::string model_arch(arch_buf);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    cparams.n_batch = (uint32_t) n_ctx;
    cparams.n_ubatch = (uint32_t) n_ctx;
    cparams.n_seq_max = 8;
    cparams.kv_unified = true;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "[!] Failed to create llama_context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    printf("[+] Model ready: arch='%s' | n_layer=%d | n_embd=%d | seq_max=%u | senses=%zu | framing=%s | pool=%s | method=%s\n",
           model_arch.c_str(), n_layer, n_embd, llama_n_seq_max(ctx), concepts.size(), framing.c_str(), pool_mode.c_str(), method.c_str());

    harvest_cb_state cb_state;
    cb_state.n_embd = n_embd;
    cb_state.n_layer = n_layer;

    const fs::path cdir = !cache_dir.empty() ? fs::path(cache_dir) : (fs::path(out_dir) / ".forge_cache");
    const std::string cache_key = sanitize_id(
        model_arch + "_L" + std::to_string(n_layer) + "_D" + std::to_string(n_embd) + "_" +
        tmpl + "_" + fs::path(model_path).stem().string());

    // 1. Thought-axis calibration (with disk caching in --cache-dir)
    std::map<int, Vec> thought_axes;
    if (!no_thought_scrub && (tmpl == "gemma4" || tmpl == "gemma4_bare")) {
        const fs::path thought_cache = cdir / ("thought_axis_" + cache_key + ".gguf");

        bool loaded_cache = false;
        if (!no_cache && fs::exists(thought_cache)) {
            if (load_cvec_gguf(thought_cache.string(), thought_axes)) {
                printf("[+] Loaded cached <|channel>thought axis (%zu layers) from %s\n",
                       thought_axes.size(), thought_cache.string().c_str());
                loaded_cache = true;
            }
        }

        if (!loaded_cache) {
            printf("[*] Extracting unconfounded <|channel>thought axis (%zu neutral sentences)...\n",
                   DEFAULT_THOUGHT_NEUTRAL.size());
            std::vector<std::vector<llama_token>> bodies;
            std::vector<std::vector<llama_token>> empty_stems(DEFAULT_THOUGHT_NEUTRAL.size());
            for (const auto & s : DEFAULT_THOUGHT_NEUTRAL) {
                bodies.push_back(tokenize_exact(vocab, s, false, false));
            }

            auto pref_thought = tokenize_exact(vocab, make_prefix_str(tmpl, DEFAULT_USER_PROMPTS[0], true), true, true);
            auto pref_direct = tokenize_exact(vocab, make_prefix_str(tmpl, DEFAULT_USER_PROMPTS[0], false), true, true);

            std::vector<std::vector<Vec>> t_pos, t_neg;
            std::vector<std::vector<double>> n_pos, n_neg;
            if (eval_prefix_shared_batch(ctx, cb_state, pref_thought, bodies, empty_stems, false, t_pos, n_pos) &&
                eval_prefix_shared_batch(ctx, cb_state, pref_direct, bodies, empty_stems, false, t_neg, n_neg)) {
                for (int il = 1; il < n_layer; ++il) {
                    Mat pm, nm;
                    for (size_t i = 0; i < bodies.size(); ++i) {
                        if (!t_pos[i][il].empty() && !t_neg[i][il].empty()) {
                            pm.push_back(t_pos[i][il]);
                            nm.push_back(t_neg[i][il]);
                        }
                    }
                    if (!pm.empty()) thought_axes[il] = estimate_unit_direction(pm, nm, "diff_mean");
                }
                if (!no_cache && !thought_axes.empty()) {
                    fs::create_directories(cdir);
                    export_cvec_gguf(thought_cache.string(), model_arch, "thought_axis", "unit", thought_axes, {1, n_layer - 1});
                    printf("[+] Cached <|channel>thought axis to %s\n", thought_cache.string().c_str());
                }
            }
        }
    }

    // 1b. Purple-prose / metaphor style axis calibration (opt-in via --prose-scrub)
    std::map<int, Vec> prose_axes;
    if (prose_scrub) {
        const fs::path prose_cache = cdir / ("prose_axis_" + cache_key + ".gguf");

        bool loaded_cache = false;
        if (!no_cache && fs::exists(prose_cache)) {
            if (load_cvec_gguf(prose_cache.string(), prose_axes)) {
                printf("[+] Loaded cached purple-prose axis (%zu layers) from %s\n",
                       prose_axes.size(), prose_cache.string().c_str());
                loaded_cache = true;
            }
        }

        if (!loaded_cache) {
            const size_t n_prose = std::min(DEFAULT_PROSE_PURPLE.size(), DEFAULT_PROSE_PLAIN.size());
            printf("[*] Extracting purple-prose/metaphor nuisance axis (%zu matched neutral pairs)...\n", n_prose);
            std::vector<std::vector<llama_token>> purple_bodies, plain_bodies;
            std::vector<std::vector<llama_token>> empty_stems(n_prose);
            for (size_t i = 0; i < n_prose; ++i) {
                purple_bodies.push_back(tokenize_exact(vocab, DEFAULT_PROSE_PURPLE[i], false, false));
                plain_bodies.push_back(tokenize_exact(vocab, DEFAULT_PROSE_PLAIN[i], false, false));
            }

            auto pref_direct = tokenize_exact(vocab, make_prefix_str(tmpl, DEFAULT_USER_PROMPTS[0], false), true, true);
            std::vector<std::vector<Vec>> p_pos, p_neg;
            std::vector<std::vector<double>> pn_pos, pn_neg;
            if (eval_prefix_shared_batch(ctx, cb_state, pref_direct, purple_bodies, empty_stems, false, p_pos, pn_pos) &&
                eval_prefix_shared_batch(ctx, cb_state, pref_direct, plain_bodies, empty_stems, false, p_neg, pn_neg)) {
                for (int il = 1; il < n_layer; ++il) {
                    Mat pm, nm;
                    for (size_t i = 0; i < n_prose; ++i) {
                        if (!p_pos[i][il].empty() && !p_neg[i][il].empty()) {
                            pm.push_back(p_pos[i][il]);
                            nm.push_back(p_neg[i][il]);
                        }
                    }
                    if (!pm.empty()) prose_axes[il] = estimate_unit_direction(pm, nm, "diff_mean");
                }
                if (!no_cache && !prose_axes.empty()) {
                    fs::create_directories(cdir);
                    export_cvec_gguf(prose_cache.string(), model_arch, "prose_axis", "unit", prose_axes, {1, n_layer - 1});
                    printf("[+] Cached purple-prose axis to %s\n", prose_cache.string().c_str());
                }
            }
        }
    }

    // 2. Harvest every selected sense
    std::map<std::string, std::map<int, Vec>> sense_scaled;
    std::map<std::string, std::map<int, Vec>> sense_units;
    std::map<std::string, std::map<int, double>> sense_scales;
    std::map<std::string, std::vector<layer_audit>> sense_audits;
    std::map<std::string, std::pair<int, int>> sense_bands;
    std::map<std::string, std::string> sense_scale_modes;

    llama_cvec_mode cvec_mode = LLAMA_CVEC_MODE_NORM_PRESERVING;
    if (causal_mode_str == "add") cvec_mode = LLAMA_CVEC_MODE_ADD;
    else if (causal_mode_str == "clamped") cvec_mode = LLAMA_CVEC_MODE_CLAMPED;

    bool user_quit = false;
    for (auto & [sense_name, ds] : concepts) {
        // Auto-bootstrap pairs if this sense has a description but no static pairs yet
        bool need_on_policy = on_policy;
        if ((ds.positive.empty() || ds.negative.empty()) && !ds.description.empty() && !on_policy) {
            const fs::path save_p = !senses_dir.empty()
                ? (fs::path(senses_dir) / (sense_name + ".json"))
                : (fs::path(out_dir) / "senses" / (sense_name + ".json"));

            bool skip_sense = false;
            uint32_t regen_offset = 0;
            while (true) {
                if (!bootstrap_sense_pairs(ctx, vocab, tmpl, sense_name, ds, auto_pairs, bootstrap_style, !no_prose_filter, save_p, regen_offset)) {
                    need_on_policy = true;
                    break;
                }
                if (!review_pairs) break;

                review_action act = review_bootstrapped_pairs(sense_name, ds, save_p);
                if (act == REVIEW_CONTINUE) break;
                if (act == REVIEW_REGEN) {
                    regen_offset += 100u;
                    continue;
                }
                if (act == REVIEW_SKIP) {
                    printf("[*] Skipping '%s'.\n", sense_name.c_str());
                    skip_sense = true;
                    break;
                }
                if (act == REVIEW_QUIT) {
                    printf("[*] Exiting before harvesting (saved JSONs remain on disk).\n");
                    user_quit = true;
                    break;
                }
            }
            if (user_quit) break;
            if (skip_sense) continue;
        }

        std::vector<std::string> pos_texts = ds.positive;
        std::vector<std::string> neg_texts = ds.negative;

        if (need_on_policy && !ds.system_hint.empty()) {
            printf("\n[*] Generating on-policy rollouts for '%s'...\n", sense_name.c_str());
            pos_texts.clear();
            neg_texts.clear();
            const int n_rollouts = auto_pairs;
            const std::string literal_rule = " Use plain, literal everyday language with no metaphors, similes, or poetic phrasing.";
            for (int r = 0; r < n_rollouts; ++r) {
                const std::string & umsg = DEFAULT_USER_PROMPTS[r % DEFAULT_USER_PROMPTS.size()];
                const std::string p_prompt = make_prefix_str(tmpl, ds.system_hint + literal_rule + "\n" + umsg, false);
                const std::string n_prompt = make_prefix_str(tmpl, "You are sitting at a desk in an ordinary quiet room. Describe one concrete everyday detail in 1 short sentence.\n" + umsg, false);
                std::string gp = generate_text(ctx, vocab, p_prompt, on_policy_tokens, 0.75f, 1000u + r);
                if (!no_prose_filter && !gp.empty() && has_purple_prose_or_metaphor(gp)) {
                    std::string retry = generate_text(ctx, vocab, p_prompt, on_policy_tokens, 0.55f, 5000u + r);
                    if (!retry.empty() && !has_purple_prose_or_metaphor(retry)) {
                        gp = std::move(retry);
                    }
                }
                std::string gn = generate_text(ctx, vocab, n_prompt, on_policy_tokens, 0.75f, 2000u + r);
                if (gn.empty() || has_negation_or_leak(gn, ds.probe_words, sense_name)) {
                    gn = DEFAULT_NEUTRAL_BASELINES[r % DEFAULT_NEUTRAL_BASELINES.size()];
                }
                if (!gp.empty() && !gn.empty()) {
                    pos_texts.push_back(std::move(gp));
                    neg_texts.push_back(std::move(gn));
                }
            }
            printf("[+] Collected %zu on-policy rollout pairs for '%s'\n", pos_texts.size(), sense_name.c_str());
        }

        // In `--framing state`, negatives are optional (defaults to clean neutral baselines)
        if (neg_texts.empty() && framing == "state" && !pos_texts.empty()) {
            neg_texts.resize(pos_texts.size());
            for (size_t i = 0; i < pos_texts.size(); ++i) {
                neg_texts[i] = DEFAULT_NEUTRAL_BASELINES[i % DEFAULT_NEUTRAL_BASELINES.size()];
            }
        }

        const size_t n_pairs = std::min(pos_texts.size(), neg_texts.size());
        if (n_pairs == 0) {
            fprintf(stderr, "[!] Skipping '%s': no positive/negative pairs available\n", sense_name.c_str());
            continue;
        }

        const std::string eff_scale_mode = !ds.scale_mode.empty() ? ds.scale_mode : scale_mode;
        sense_scale_modes[sense_name] = eff_scale_mode;

        printf("\n==============================================================================================\n");
        printf(" HARVESTING & AUDITING: '%s' (%zu pairs, framing=%s, method=%s)\n",
               sense_name.c_str(), n_pairs, framing.c_str(), method.c_str());
        printf("==============================================================================================\n");

        std::vector<std::vector<Vec>> pos_raw, neg_raw;
        std::vector<std::vector<double>> pos_norms, neg_norms;

        if (framing == "state") {
            std::vector<std::vector<llama_token>> pos_prefs(n_pairs), neg_prefs(n_pairs), conts(n_pairs);
            for (size_t i = 0; i < n_pairs; ++i) {
                const std::string p_user =
                    "[Immediate bodily sensation right now: " + pos_texts[i] + "] Continue talking naturally.";
                const std::string n_user =
                    "[Immediate bodily state right now: " + neg_texts[i] + "] Continue talking naturally.";
                pos_prefs[i] = tokenize_exact(vocab, make_prefix_str(tmpl, p_user, false), true, true);
                neg_prefs[i] = tokenize_exact(vocab, make_prefix_str(tmpl, n_user, false), true, true);
                conts[i] = tokenize_exact(
                    vocab,
                    DEFAULT_STATE_CONTINUATIONS[i % DEFAULT_STATE_CONTINUATIONS.size()],
                    false,
                    false);
            }
            if (!eval_state_framed_batch(ctx, cb_state, pos_prefs, conts, pos_raw, pos_norms) ||
                !eval_state_framed_batch(ctx, cb_state, neg_prefs, conts, neg_raw, neg_norms)) {
                fprintf(stderr, "[!] State-framed harvesting failed for '%s'\n", sense_name.c_str());
                continue;
            }
        } else {
            std::vector<std::vector<llama_token>> pos_bodies(n_pairs), neg_bodies(n_pairs), stems(n_pairs);
            for (size_t i = 0; i < n_pairs; ++i) {
                pos_bodies[i] = tokenize_exact(vocab, pos_texts[i], false, false);
                neg_bodies[i] = tokenize_exact(vocab, neg_texts[i], false, false);
                stems[i] = tokenize_exact(vocab, DEFAULT_STEMS[i % DEFAULT_STEMS.size()], false, false);
            }

            auto shared_pref = tokenize_exact(vocab, make_prefix_str(tmpl, DEFAULT_USER_PROMPTS[0], false), true, true);
            const bool use_stem = (pool_mode == "stem");
            if (!eval_prefix_shared_batch(ctx, cb_state, shared_pref, pos_bodies, stems, use_stem, pos_raw, pos_norms) ||
                !eval_prefix_shared_batch(ctx, cb_state, shared_pref, neg_bodies, stems, use_stem, neg_raw, neg_norms)) {
                fprintf(stderr, "[!] Harvesting failed for '%s'\n", sense_name.c_str());
                continue;
            }
        }

        printf("  %-5s | %-7s | %-7s | %-7s | %-6s | %-6s | %-7s | %-6s | %-7s | %-6s | %s\n",
               "Layer", "LOO-Cos", "MinCos", "LOO-Acc", "SNR", "Delta", "||h_l||", "||v||", "Thought", "Prose", "Status");
        printf("  -------------------------------------------------------------------------------------------------------\n");

        std::vector<layer_audit> audits;
        for (int il = 1; il < n_layer; ++il) {
            Mat pm, nm, pdm, ndm;
            double norm_sum = 0.0;
            for (size_t i = 0; i < n_pairs; ++i) {
                if (pos_raw[i][il].empty() || neg_raw[i][il].empty()) continue;
                pm.push_back(pos_raw[i][il]);
                nm.push_back(neg_raw[i][il]);
                norm_sum += 0.5 * (pos_norms[i][il] + neg_norms[i][il]);
                if (!pos_raw[i][il - 1].empty() && !neg_raw[i][il - 1].empty()) {
                    pdm.push_back(sub_f(pos_raw[i][il], pos_raw[i][il - 1]));
                    ndm.push_back(sub_f(neg_raw[i][il], neg_raw[i][il - 1]));
                }
            }
            if (pm.empty()) continue;

            const double mean_h_norm = norm_sum / (double) pm.size();
            const Vec * t_ptr = thought_axes.count(il) ? &thought_axes[il] : nullptr;
            const Vec * p_ptr = prose_axes.count(il) ? &prose_axes[il] : nullptr;
            const Mat * pd_ptr = (pdm.size() == pm.size()) ? &pdm : nullptr;
            const Mat * nd_ptr = (ndm.size() == nm.size()) ? &ndm : nullptr;

            Vec scaled_v, unit_v;
            layer_audit a;
            compute_and_audit_layer(
                il, pm, nm, pd_ptr, nd_ptr, t_ptr, p_ptr, mean_h_norm,
                method, eff_scale_mode, residual_frac, scaled_v, unit_v, a);

            sense_scaled[sense_name][il] = std::move(scaled_v);
            sense_units[sense_name][il] = std::move(unit_v);
            sense_scales[sense_name][il] = a.applied_norm;
            audits.push_back(a);

            printf("  L%-4d | %7.3f | %7.3f | %6.1f%% | %6.2f | %6.2f | %7.2f | %6.3f | %7.4f | %6.4f | %s\n",
                   a.layer, a.loo_cos_mean, a.loo_cos_min, a.loo_acc * 100.0,
                   a.snr, a.delta_origin_snr, a.residual_norm, a.applied_norm, a.thought_scrubbed, a.prose_scrubbed,
                   a.status.c_str());
        }

        auto band = (ds.il_start > 0 && ds.il_end >= ds.il_start)
            ? std::make_pair(ds.il_start, std::min(ds.il_end, n_layer - 1))
            : recommend_layer_band(audits);
        sense_bands[sense_name] = band;
        printf("  [Recommended Band] L%d..=L%d\n", band.first, band.second);

        if (causal_opt && !ds.probe_words.empty()) {
            optimize_causal_weights(
                ctx, vocab, tmpl, ds.probe_words, band.first, band.second, n_embd,
                sense_scaled[sense_name], audits, cvec_mode, causal_kl_weight, 1.0, causal_passes);
            for (int il = band.first; il <= band.second; ++il) {
                if (sense_scaled[sense_name].count(il)) {
                    sense_scales[sense_name][il] = norm_f(sense_scaled[sense_name][il]);
                }
            }
        }

        sense_audits[sense_name] = std::move(audits);
    }

    if (user_quit && sense_scaled.empty()) {
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    // Remove any existing senses that were freshly re-forged in this run
    for (const auto & [name, _] : sense_scaled) {
        existing_scaled.erase(name);
        existing_units.erase(name);
        existing_scales.erase(name);
    }

    // 3. Cross-sense orthogonality (incremental Gram-Schmidt append OR full Symmetric Lowdin)
    auto print_cross_matrix = [&](const char * title, const std::map<std::string, std::map<int, Vec>> & all_u) {
        if (all_u.size() < 2) return;
        printf("\n==============================================================================================\n");
        printf(" %s\n", title);
        printf("==============================================================================================\n");
        std::vector<std::string> names;
        for (const auto & [n, _] : all_u) names.push_back(n);
        printf("  %-16s", "");
        for (const auto & n : names) printf("%16s", n.c_str());
        printf("\n");
        for (const auto & a : names) {
            printf("  %-16s", a.c_str());
            for (const auto & b : names) {
                double sum = 0.0;
                int cnt = 0;
                for (const auto & [il, va] : all_u.at(a)) {
                    auto it = all_u.at(b).find(il);
                    if (it != all_u.at(b).end() && it->second.size() == va.size()) {
                        sum += dot_f(va, it->second);
                        ++cnt;
                    }
                }
                printf("%16.4f", cnt > 0 ? sum / cnt : 0.0);
            }
            printf("\n");
        }
    };

    std::map<std::string, std::map<int, Vec>> combined_units = existing_units;
    for (const auto & [n, l] : sense_units) combined_units[n] = l;
    print_cross_matrix("CROSS-SENSE ORTHOGONALITY (BEFORE DECORRELATION)", combined_units);

    const std::string eff_decorr_mode = !decorrelate_mode.empty()
        ? decorrelate_mode
        : (!existing_units.empty() ? "append" : "lowdin");

    if (decorrelate && combined_units.size() >= 2) {
        if (eff_decorr_mode == "append" && !existing_units.empty()) {
            printf("\n[*] Incremental Gram-Schmidt orthogonalization against %zu existing sense(s)...\n", existing_units.size());
            gram_schmidt_append_decorrelate(existing_units, sense_units, sense_scaled, sense_scales);
            combined_units = existing_units;
            for (const auto & [n, l] : sense_units) combined_units[n] = l;
            print_cross_matrix("CROSS-SENSE ORTHOGONALITY (AFTER INCREMENTAL APPEND)", combined_units);
        } else {
            printf("\n[*] Full Symmetric Lowdin orthogonalization across %zu sense(s)...\n", combined_units.size());
            std::map<std::string, std::map<int, Vec>> all_scaled = existing_scaled;
            std::map<std::string, std::map<int, double>> all_scales = existing_scales;
            for (const auto & [n, l] : sense_scaled) all_scaled[n] = l;
            for (const auto & [n, l] : sense_scales) all_scales[n] = l;
            lowdin_decorrelate(combined_units, all_scaled, all_scales);
            sense_scaled = std::move(all_scaled);
            sense_units = combined_units;
            for (const auto & [n, meta] : existing_metas) {
                if (!sense_bands.count(n) && sense_scaled.count(n)) {
                    sense_bands[n] = {
                        meta.rec_il_start > 0 ? meta.rec_il_start : sense_scaled[n].begin()->first,
                        meta.rec_il_end > 0 ? meta.rec_il_end : sense_scaled[n].rbegin()->first,
                    };
                    sense_scale_modes[n] = meta.scale_mode.empty() ? scale_mode : meta.scale_mode;
                }
            }
            print_cross_matrix("CROSS-SENSE ORTHOGONALITY (AFTER SYMMETRIC LOWDIN)", combined_units);
        }
    }

    // 4. Export GGUF files + run any --combine expressions + optional --push to sensory_payload.dll
    json report;
    report["model_path"] = model_path;
    report["arch"] = model_arch;
    report["n_layer"] = n_layer;
    report["n_embd"] = n_embd;
    report["method"] = method;
    report["framing"] = framing;
    report["pool_mode"] = pool_mode;
    report["scale_mode"] = scale_mode;
    report["on_policy"] = on_policy;
    report["causal_opt"] = causal_opt;
    report["decorrelate_senses"] = decorrelate;
    report["decorrelate_mode"] = eff_decorr_mode;

    printf("\n==============================================================================================\n");
    printf(" EXPORTING CONTROL VECTORS (ready for sensory_payload.dll)\n");
    printf("==============================================================================================\n");

    std::map<std::string, std::map<int, Vec>> full_bank = existing_scaled;
    for (const auto & [sense_name, layer_vecs] : sense_scaled) {
        full_bank[sense_name] = layer_vecs;
        const fs::path gguf_path = fs::absolute(fs::path(out_dir) / ("sense_" + sense_name + ".gguf"));
        const auto band = sense_bands[sense_name];
        const std::string sm = sense_scale_modes.count(sense_name) ? sense_scale_modes[sense_name] : scale_mode;
        if (!export_cvec_gguf(gguf_path.string(), model_arch, sense_name, sm, layer_vecs, band)) {
            fprintf(stderr, "[!] Failed to write %s\n", gguf_path.string().c_str());
            continue;
        }

        json load_req = {
            {"name", sense_name},
            {"gguf_path", gguf_path.string()},
            {"il_start", band.first},
            {"il_end", band.second},
        };
        printf("  [+] %s\n", gguf_path.string().c_str());
        printf("      POST /load -> %s\n", load_req.dump().c_str());
        if (!push_url.empty()) {
            push_sense_to_bridge(push_url, sense_name, gguf_path.string(), band);
        }

        if (sense_audits.count(sense_name)) {
            json layers_json = json::array();
            for (const auto & a : sense_audits[sense_name]) {
                layers_json.push_back({
                    {"layer", a.layer},
                    {"loo_cos_mean", a.loo_cos_mean},
                    {"loo_cos_min", a.loo_cos_min},
                    {"loo_acc", a.loo_acc},
                    {"snr", a.snr},
                    {"delta_origin_snr", a.delta_origin_snr},
                    {"residual_norm", a.residual_norm},
                    {"applied_norm", a.applied_norm},
                    {"causal_weight", a.causal_weight},
                    {"thought_scrubbed", a.thought_scrubbed},
                    {"prose_scrubbed", a.prose_scrubbed},
                    {"status", a.status},
                });
            }
            report["senses"][sense_name] = {
                {"gguf_path", gguf_path.string()},
                {"recommended_il_start", band.first},
                {"recommended_il_end", band.second},
                {"layers", layers_json},
            };
        }
    }

    for (const auto & spec : combine_specs) {
        combine_expr expr;
        std::string err;
        if (!parse_combine_expr(spec, expr, err) || !eval_combine_expr(expr, full_bank, full_bank[expr.out_name], err)) {
            fprintf(stderr, "[!] --combine failed (%s): %s\n", spec.c_str(), err.c_str());
            continue;
        }
        const auto & combined = full_bank[expr.out_name];
        std::pair<int, int> band = {combined.begin()->first, combined.rbegin()->first};
        for (const auto & [_, src_name] : expr.terms) {
            if (sense_bands.count(src_name)) {
                band = sense_bands[src_name];
                break;
            }
        }
        const fs::path gguf_path = fs::absolute(fs::path(out_dir) / ("sense_" + expr.out_name + ".gguf"));
        export_cvec_gguf(gguf_path.string(), model_arch, expr.out_name, "combined", combined, band);
        printf("  [+] Composite '%s' -> %s\n", expr.out_name.c_str(), gguf_path.string().c_str());
        if (!push_url.empty()) push_sense_to_bridge(push_url, expr.out_name, gguf_path.string(), band);
    }

    const fs::path report_path = fs::absolute(fs::path(out_dir) / "audit_report.json");
    std::ofstream rf(report_path);
    rf << report.dump(2) << "\n";
    printf("\n[+] Audit report saved: %s\n", report_path.string().c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
