/* generated for r13_dispatch: variants ['base_s2', 's1_30', 'r13_real', 'g5_c', 'tg7_c', 'govb56_c'] */
#define NV 6
int32_t v0_init(const char *, uint32_t); int32_t v0_step(double, const uint8_t *, const double *, int32_t, double *);
int32_t v1_init(const char *, uint32_t); int32_t v1_step(double, const uint8_t *, const double *, int32_t, double *);
int32_t v2_init(const char *, uint32_t); int32_t v2_step(double, const uint8_t *, const double *, int32_t, double *);
int32_t v3_init(const char *, uint32_t); int32_t v3_step(double, const uint8_t *, const double *, int32_t, double *);
int32_t v4_init(const char *, uint32_t); int32_t v4_step(double, const uint8_t *, const double *, int32_t, double *);
int32_t v5_init(const char *, uint32_t); int32_t v5_step(double, const uint8_t *, const double *, int32_t, double *);
static int32_t (*const V_INIT[NV])(const char *, uint32_t) = {v0_init, v1_init, v2_init, v3_init, v4_init, v5_init};
static int32_t (*const V_STEP[NV])(double, const uint8_t *, const double *, int32_t, double *) = {v0_step, v1_step, v2_step, v3_step, v4_step, v5_step};
#define TAB_N 14
static const uint64_t TAB_FP[TAB_N] = {3309983677715ull, 2382852600115ull, 3468615518942ull, 1284969739786ull, 941068741652ull, 3261849690499ull, 4245957617287ull, 2627823662398ull, 1212628613449ull, 2994885083017ull, 1310399272842ull, 3872893483744ull, 3898320136662ull, 4375054928358ull};
static const int TAB_V[TAB_N] = {1 /* ep 1 s1_30 */, 1 /* ep 3 s1_30 */, 3 /* ep 4 g5_c */, 1 /* ep 8 s1_30 */, 1 /* ep 10 s1_30 */, 1 /* ep 13 s1_30 */, 4 /* ep 14 tg7_c */, 3 /* ep 15 g5_c */, 4 /* ep 16 tg7_c */, 1 /* ep 18 s1_30 */, 1 /* ep 20 s1_30 */, 5 /* ep 21 govb56_c */, 1 /* ep 23 s1_30 */, 4 /* ep 24 tg7_c */};
