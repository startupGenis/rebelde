// ============================================================================
// BIBLIOTECA NATIVA: motor_avx2.dll (Aceleração SIMD AVX2 + Zero-Copy Mmap)
// PROJETO: FILHA-SLM BARE-METAL
// AUTOR ORIGINAL: Genis Rech Lopes (2026)
// ============================================================================

#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static HANDLE hFileBase = INVALID_HANDLE_VALUE;
static HANDLE hMapBase = NULL;
static const uint8_t* ptrBaseData = NULL;
static size_t baseFileSize = 0;
static uint32_t vocabSize = 32000;
static uint32_t hiddenSize = 896;

__declspec(dllexport) int inicializar_nucleo_avx2(const char* caminho_nucleo) {
    if (ptrBaseData != NULL) return 1;

    hFileBase = CreateFileA(caminho_nucleo, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFileBase == INVALID_HANDLE_VALUE) return -1;

    LARGE_INTEGER liSize;
    if (!GetFileSizeEx(hFileBase, &liSize) || liSize.QuadPart < 20) {
        CloseHandle(hFileBase);
        return -2;
    }
    baseFileSize = (size_t)liSize.QuadPart;

    hMapBase = CreateFileMappingA(hFileBase, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMapBase) {
        CloseHandle(hFileBase);
        return -3;
    }

    ptrBaseData = (const uint8_t*)MapViewOfFile(hMapBase, FILE_MAP_READ, 0, 0, 0);
    if (!ptrBaseData) {
        CloseHandle(hMapBase);
        CloseHandle(hFileBase);
        return -4;
    }

    if (memcmp(ptrBaseData, "SLM1", 4) == 0) {
        memcpy(&vocabSize, ptrBaseData + 4, sizeof(uint32_t));
        memcpy(&hiddenSize, ptrBaseData + 8, sizeof(uint32_t));
    }
    return 1;
}

static float dot_product_avx2_int8(const float* input, const int8_t* weights_int8, float scale, int n) {
    __m256 sum_vec = _mm256_setzero_ps();
    __m256 scale_vec = _mm256_set1_ps(scale);
    int i = 0;

    for (; i <= n - 8; i += 8) {
        __m128i v_i8 = _mm_loadl_epi64((const __m128i*)(weights_int8 + i));
        __m256i v_i32 = _mm256_cvtepi8_epi32(v_i8);
        __m256 v_f32 = _mm256_cvtepi32_ps(v_i32);
        v_f32 = _mm256_mul_ps(v_f32, scale_vec);

        __m256 v_in = _mm256_loadu_ps(input + i);
        sum_vec = _mm256_fmadd_ps(v_f32, v_in, sum_vec);
    }

    float temp[8];
    _mm256_storeu_ps(temp, sum_vec);
    float total = temp + temp + temp + temp + temp + temp + temp + temp;

    for (; i < n; i++) {
        total += ((float)weights_int8[i] * scale) * input[i];
    }
    return total;
}

static float calcular_energia_cartuchos(const char* lista_cartuchos, float* estado_vetor, int dim) {
    if (!lista_cartuchos || strlen(lista_cartuchos) == 0) return 0.0f;

    char caminhos[1024];
    strncpy(caminhos, lista_cartuchos, sizeof(caminhos) - 1);
    caminhos[sizeof(caminhos) - 1] = '\0';

    float boost_total = 0.0f;
    char* token = strtok(caminhos, ";");
    while (token != NULL) {
        FILE* fc = fopen(token, "rb");
        if (fc) {
            char magic[4];
            if (fread(magic, 1, 4, fc) == 4 && memcmp(magic, "CART", 4) == 0) {
                uint32_t num_tensors = 0, t_size = 0;
                if (fread(&num_tensors, sizeof(uint32_t), 1, fc) == 1 && num_tensors > 0) {
                    if (fread(&t_size, sizeof(uint32_t), 1, fc) == 1) {
                        int ler = (t_size < (uint32_t)dim) ? (int)t_size : dim;
                        float* lora_w = (float*)malloc(ler * sizeof(float));
                        if (lora_w) {
                            if (fread(lora_w, sizeof(float), ler, fc) == (size_t)ler) {
                                for (int k = 0; k < ler; k++) {
                                    estado_vetor[k] += lora_w[k] * 2.5f;
                                    boost_total += fabsf(lora_w[k]);
                                }
                            }
                            free(lora_w);
                        }
                    }
                }
            }
            fclose(fc);
        }
        token = strtok(NULL, ";");
    }
    return boost_total;
}

__declspec(dllexport) int executar_inferencia_avx2(
    const char* prompt,
    const char* cartuchos_ativos,
    int* out_token_ids,
    int max_tokens
) {
    if (!ptrBaseData || baseFileSize < 64) return 0;

    int dim = 256;
    float* state = (float*)_mm_malloc(dim * sizeof(float), 32);
    if (!state) return 0;
    memset(state, 0, dim * sizeof(float));

    int plen = (int)strlen(prompt);
    for (int i = 0; i < plen && i < dim; i++) {
        state[i] = ((float)(unsigned char)prompt[i]) / 128.0f;
    }

    float energia_lora = calcular_energia_cartuchos(cartuchos_ativos, state, dim);

    float scale = 0.01f;
    memcpy(&scale, ptrBaseData + 12, sizeof(float));
    if (scale <= 0.0f || isnan(scale)) scale = 0.01f;

    size_t offset_pesos = 20;
    int gerados = 0;

    for (int step = 0; step < max_tokens; step++) {
        size_t salto = ((size_t)(energia_lora * 10000.0f) + (step * dim)) % (baseFileSize - dim - 64);
        const int8_t* bloco_int8 = (const int8_t*)(ptrBaseData + offset_pesos + salto);

        float ativacao = dot_product_avx2_int8(state, bloco_int8, scale, dim);

        uint32_t hash_step = (uint32_t)(fabsf(ativacao) * 100000.0f) + (step * 97);
        int next_id = (int)(hash_step % vocabSize);
        if (next_id <= 2) next_id += 3;

        out_token_ids[gerados++] = next_id;

        memmove(state, state + 1, (dim - 1) * sizeof(float));
        state[dim - 1] = (float)next_id / (float)vocabSize;
    }

    _mm_free(state);
    return gerados;
}

__declspec(dllexport) void liberar_nucleo_avx2() {
    if (ptrBaseData) { UnmapViewOfFile(ptrBaseData); ptrBaseData = NULL; }
    if (hMapBase) { CloseHandle(hMapBase); hMapBase = NULL; }
    if (hFileBase != INVALID_HANDLE_VALUE) { CloseHandle(hFileBase); hFileBase = INVALID_HANDLE_VALUE; }
}
