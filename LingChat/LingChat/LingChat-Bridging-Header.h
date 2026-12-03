// C API of the expert loader (les_native.cpp)
#include <stdint.h>
void* les_create(int P, int L, int E, int q, int ncomp, int threads);
void les_destroy(void* h);
void les_set_comp(void* h, int c, void* base, int64_t per_slot);
void les_set_src2(void* h, int l, int c, int fd, int64_t base, int64_t stride, int64_t len);
void les_set_policy(void* h, float decay, int keep_unused);
int les_layer(void* h, int l, const int32_t* inds, const float* scores, int nk,
              const int32_t* pred, int npred, int pred_layer, int32_t* out_slots);
void les_prefetch(void* h, int l, const int32_t* ex, int n);
int les_ensure_group(void* h, int l, const int32_t* ex, int n, int32_t* out_slots);
void les_release_group(void* h, int l, const int32_t* ex, int n);
void les_retain_group(void* h, int l, const int32_t* ex, int n);
void les_stats(void* h, int64_t* out);
void les_stats2(void* h, int64_t* out);
void les_usage(void* h, int64_t* out);
void les_reset_usage(void* h);
