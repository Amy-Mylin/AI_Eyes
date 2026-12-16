/* 一次遍历计算双向ORB最近两邻，保留距离相同时较小的原始索引。 */
#include <stdint.h>
#include <limits.h>
#include <stddef.h>
#include <stdlib.h>
#include <omp.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline int distance32(const uint8_t *a, const uint8_t *b) {
#if defined(__aarch64__)
    uint8x16_t first=vcntq_u8(veorq_u8(vld1q_u8(a),vld1q_u8(b)));
    uint8x16_t second=vcntq_u8(veorq_u8(vld1q_u8(a+16),vld1q_u8(b+16)));
    return (int)vaddvq_u8(first)+(int)vaddvq_u8(second);
#else
    int sum=0;
    for(int i=0;i<32;i++)sum+=__builtin_popcount((unsigned)(a[i]^b[i]));
    return sum;
#endif
}
int binary_neighbors(const uint8_t *a,int n,const uint8_t *b,int m,
                     int *forward_index,int *forward_distance,
                     int *reverse_index,int *reverse_distance) {
    if(n<2||m<2)return -1;
    int threads=2;
    int *distances=malloc((size_t)threads*m*2*sizeof(int));
    int *indexes=malloc((size_t)threads*m*2*sizeof(int));
    if(!distances||!indexes){free(distances);free(indexes);return -1;}
    for(int j=0;j<threads*m*2;j++){distances[j]=INT_MAX;indexes[j]=-1;}
#pragma omp parallel for num_threads(threads) schedule(static)
    for(int i=0;i<n;i++) {
        int *reverse_distance=distances+(size_t)omp_get_thread_num()*m*2;
        int *reverse_index=indexes+(size_t)omp_get_thread_num()*m*2;
        int d0=INT_MAX,d1=INT_MAX,j0=-1,j1=-1;
        for(int j=0;j<m;j++) {
            int d=distance32(a+32*(size_t)i,b+32*(size_t)j);
            if(d<d0) {d1=d0;j1=j0;d0=d;j0=j;}
            else if(d<d1) {d1=d;j1=j;}
            if(d<reverse_distance[2*j]) {
                reverse_distance[2*j+1]=reverse_distance[2*j];
                reverse_index[2*j+1]=reverse_index[2*j];
                reverse_distance[2*j]=d;reverse_index[2*j]=i;
            } else if(d<reverse_distance[2*j+1]) {
                reverse_distance[2*j+1]=d;reverse_index[2*j+1]=i;
            }
        }
        forward_index[2*i]=j0;forward_index[2*i+1]=j1;
        forward_distance[2*i]=d0;forward_distance[2*i+1]=d1;
    }
    for(int j=0;j<m;j++) {
        int d0=INT_MAX,d1=INT_MAX,i0=-1,i1=-1;
        for(int thread=0;thread<threads;thread++)for(int k=0;k<2;k++) {
            int at=thread*m*2+j*2+k,d=distances[at],i=indexes[at];
            if(i<0)continue;
            if(d<d0||(d==d0&&(i0<0||i<i0))){d1=d0;i1=i0;d0=d;i0=i;}
            else if(d<d1||(d==d1&&(i1<0||i<i1))){d1=d;i1=i;}
        }
        reverse_distance[2*j]=d0;reverse_distance[2*j+1]=d1;
        reverse_index[2*j]=i0;reverse_index[2*j+1]=i1;
    }
    free(distances);free(indexes);
    return 0;
}
