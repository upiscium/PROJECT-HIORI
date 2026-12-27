// Runs token lists through llama.cpp (b13729) and prints numbers only (and the token ids of sampled replies).
// Usage: llama_probe MODEL.gguf JOBS [LORA.gguf]
// A job per line:  S seed limit n ids...   |   F n_prompt n ids...   |   L start n ids...
#include "llama.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static const int CTX = 8192, BATCH = 2048;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void die(const char * what) { fprintf(stderr, "stop: %s\n", what); exit(1); }

struct Top { int first; float gap; };
static Top top(const float * l, int n) {
    int a = 0; float second = -INFINITY;
    for (int i = 1; i < n; i++) { if (l[i] > l[a]) { second = l[a]; a = i; } else if (l[i] > second) second = l[i]; }
    return {a, l[a] - second};
}
static double nll(const float * l, int n, int want) {
    double most = -INFINITY, sum = 0;
    for (int i = 0; i < n; i++) most = std::max(most, (double) l[i]);
    for (int i = 0; i < n; i++) sum += std::exp(l[i] - most);
    return -(l[want] - most - std::log(sum));
}

// reads ids[from, to); asks for the scores of every position >= wanted, and hands them over
template <class F> static void feed(llama_context * ctx, llama_batch & b, const std::vector<int> & ids, int from, int to, int wanted, F each) {
    for (int at = from; at < to; at += BATCH) {
        b.n_tokens = std::min(BATCH, to - at);
        for (int i = 0; i < b.n_tokens; i++) {
            b.token[i] = ids[at + i]; b.pos[i] = at + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = at + i >= wanted;
        }
        if (llama_decode(ctx, b)) die("decode failed");
        for (int i = 0; i < b.n_tokens; i++) if (b.logits[i]) each(at + i, llama_get_logits_ith(ctx, i));
    }
    llama_synchronize(ctx);
}

int main(int argc, char ** argv) {
    if (argc < 3) die("usage");
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr); }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) die("no GPU");
    auto mp = llama_model_default_params(); mp.n_gpu_layers = getenv("LAYERS") ? atoi(getenv("LAYERS")) : 999;  // LAYERS: for a model that does not fit
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) die("the model did not load");
    auto cp = llama_context_default_params(); cp.n_ctx = CTX; cp.n_batch = BATCH; cp.n_ubatch = 512;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("no context");
    if (argc > 3) {
        llama_adapter_lora * lora = llama_adapter_lora_init(model, argv[3]);
        float scale = 1.0f;
        if (!lora || llama_set_adapters_lora(ctx, &lora, 1, &scale)) die("the LoRA did not load");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_batch b = llama_batch_init(BATCH, 0, 1);
    std::ifstream jobs(argv[2]);
    std::string line;
    while (std::getline(jobs, line)) {
        std::istringstream in(line);
        std::string kind; int x = 0, limit = 0, n = 0;
        in >> kind >> x; if (kind == "S") in >> limit; in >> n;
        std::vector<int> ids(n);
        for (int & id : ids) in >> id;
        if (!in || n + limit > CTX) die("a bad job");
        llama_memory_clear(llama_get_memory(ctx), true);
        const double began = now();
        if (kind == "S") {
            llama_sampler * s = llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(s, llama_sampler_init_temp(0.7f));
            if (getenv("TOP_K")) llama_sampler_chain_add(s, llama_sampler_init_top_k(atoi(getenv("TOP_K"))));  // the app has 64, from the model's own settings
            llama_sampler_chain_add(s, llama_sampler_init_top_p(0.95f, 1));
            llama_sampler_chain_add(s, llama_sampler_init_dist(x));
            feed(ctx, b, ids, 0, n, n - 1, [](int, const float *) {});
            std::vector<int> made{llama_sampler_sample(s, ctx, -1)};
            const double first = now();
            while ((int) made.size() < limit && !llama_vocab_is_eog(vocab, made.back())) {
                ids.push_back(made.back());
                feed(ctx, b, ids, (int) ids.size() - 1, (int) ids.size(), (int) ids.size() - 1, [](int, const float *) {});
                made.push_back(llama_sampler_sample(s, ctx, -1));
            }
            const double ended = now();
            llama_sampler_free(s);
            printf("{\"kind\":\"S\",\"input_tokens\":%d,\"tokens\":%zu,\"first_seconds\":%.4f,\"seconds\":%.4f,\"per_second\":", n, made.size(), first - began, ended - began);
            if (made.size() > 1) printf("%.3f", (made.size() - 1) / (ended - first)); else printf("null");
            printf(",\"ids\":[");
            for (size_t i = 0; i < made.size(); i++) printf("%s%d", i ? "," : "", made[i]);
            printf("]}\n");
        } else if (kind == "F") {  // x: the length of the prompt; the rest is the reference
            std::vector<Top> found;
            feed(ctx, b, ids, 0, x, x - 1, [&](int, const float * l) { found.push_back(top(l, n_vocab)); });
            for (int at = x; at < n - 1; at++) feed(ctx, b, ids, at, at + 1, at, [&](int, const float * l) { found.push_back(top(l, n_vocab)); });
            printf("{\"kind\":\"F\",\"first\":[");
            for (size_t i = 0; i < found.size(); i++) printf("%s%d", i ? "," : "", found[i].first);
            printf("],\"gap\":[");
            for (size_t i = 0; i < found.size(); i++) printf("%s%.4f", i ? "," : "", found[i].gap);
            printf("]}\n");
        } else if (kind == "L") {  // x: where the target begins
            double sum = 0;
            feed(ctx, b, ids, 0, n - 1, x - 1, [&](int at, const float * l) { sum += nll(l, n_vocab, ids[at + 1]); });
            printf("{\"kind\":\"L\",\"loss\":%.6f}\n", sum / (n - x));
        } else die("a bad job");
        fflush(stdout);
    }
    llama_batch_free(b); llama_free(ctx); llama_model_free(model);
}
