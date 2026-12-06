#include "weights.h"

static float image[CHANNELS * 48 * 64], aux[19];
static float first[8 * 24 * 32], second[12 * 12 * 16], third[16 * 6 * 8];
static float prediction[OUTPUTS];

float *model_input(void) { return image; }
float *model_aux(void) { return aux; }
float *model_output(void) { return prediction; }

static float relu(float x) { return x > 0 ? x : 0; }

static void stride_conv(const float *input, float *output, int ci, int co,
                        int h, int w, const float *weight, const float *bias) {
    const int oh = h / 2, ow = w / 2;
    for (int c = 0; c < co; ++c) {
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                float value = bias[c];
                for (int i = 0; i < ci; ++i) {
                    for (int dy = 0; dy < 3; ++dy) {
                        const int sy = 2 * y + dy - 1;
                        if ((unsigned)sy >= (unsigned)h) continue;
                        for (int dx = 0; dx < 3; ++dx) {
                            const int sx = 2 * x + dx - 1;
                            if ((unsigned)sx >= (unsigned)w) continue;
                            value += input[(i * h + sy) * w + sx] *
                                     weight[((c * ci + i) * 3 + dy) * 3 + dx];
                        }
                    }
                }
                output[(c * oh + y) * ow + x] = relu(value);
            }
        }
    }
}

void model_infer(void) {
    stride_conv(image, first, CHANNELS, 8, 48, 64, first_weight, first_bias);
    stride_conv(first, second, 8, 12, 24, 32, second_weight, second_bias);
    stride_conv(second, third, 12, 16, 12, 16, third_weight, third_bias);
#if IS_DEPTH
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < 16; ++x) {
            float value = output_bias[0];
            for (int c = 0; c < 12; ++c)
                value += second[(c * 12 + y) * 16 + x] * output_weight[c];
            for (int c = 0; c < 16; ++c)
                value += third[(c * 6 + y / 2) * 8 + x / 2] * output_weight[12 + c];
            prediction[y * 16 + x] = value;
        }
    }
#else
    float hidden[16];
    for (int c = 0; c < 16; ++c) {
        const float *weight = hidden_weight + c * (768 + 19);
        float value = hidden_bias[c];
        for (int i = 0; i < 768; ++i) value += third[i] * weight[i];
        for (int i = 0; i < 19; ++i) value += aux[i] * weight[768 + i];
        hidden[c] = relu(value);
    }
    for (int c = 0; c < 3; ++c) {
        float value = output_bias[c];
        for (int i = 0; i < 16; ++i) value += hidden[i] * output_weight[c * 16 + i];
        prediction[c] = value;
    }
#endif
}
