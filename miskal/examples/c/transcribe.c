/* gcc -O2 -Iinclude examples/c/transcribe.c -Ltarget/release -llct_engine -Wl,-rpath,$PWD/target/release -o target/transcribe_c */
#include <stdio.h>
#include "lct.h"
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL.lct2 SPM.model WAV...\n", argv[0]); return 2; }
    LctHandle *h = lct_load(argv[1], argv[2], 0, 0, 0);
    if (!h) return 1;
    for (int i = 3; i < argc; i++) {
        char *t = lct_transcribe_file(h, argv[i]);
        printf("%s\t%s\n", argv[i], t ? t : "(error)");
        lct_free_string(t);
    }
    lct_free(h);
    return 0;
}
