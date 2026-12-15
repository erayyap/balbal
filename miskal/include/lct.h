/* lct-engine C API: loopctc v2 (.lct2) speech recognition on the CPU. Link with -llct_engine (liblct_engine.so / .a). */
#ifndef LCT_H
#define LCT_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct LctHandle LctHandle;
/* kernel: 0 = int8 (default), 1 = f32 (token-identical to PyTorch), 2 = ref. tight: 1 = smaller weights in RAM (~10 % slower).
   beam: 0 = RNN-T greedy, k > 0 = beam search. Returns NULL on error (message on stderr). */
LctHandle *lct_load(const char *model_path, const char *spm_path, int kernel, int tight, int beam);
/* mono float samples in [-1, 1]; any sample rate (resampled). Returns a UTF-8 string to free with lct_free_string, or NULL. */
char *lct_transcribe_pcm(const LctHandle *h, const float *samples, size_t n, uint32_t sample_rate);
/* WAV file (PCM 8/16/24/32 or float, any channels / rate). */
char *lct_transcribe_file(const LctHandle *h, const char *wav_path);
void lct_free_string(char *s);
void lct_free(LctHandle *h);
#ifdef __cplusplus
}
#endif
#endif
