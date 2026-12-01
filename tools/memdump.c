// memdump <pid> <hexaddr> <len> <out> : read another process' memory (root)
#define _FILE_OFFSET_BITS 64
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(int c, char **v) {
    char p[64]; snprintf(p, sizeof p, "/proc/%s/mem", v[1]);
    int fd = open(p, O_RDONLY); if (fd < 0) { perror("open"); return 1; }
    unsigned long long a = strtoull(v[2], 0, 16); size_t n = atoi(v[3]);
    char *b = malloc(n); ssize_t r = pread64(fd, b, n, (off64_t)a);
    FILE *o = fopen(v[4], "wb"); if (r > 0) fwrite(b, 1, r, o); fclose(o);
    printf("read %zd\n", r); return 0;
}
