// Shared Metal/CUDA operations for Qwen4-35B. One group per stream or token.
// The host checks the fixed geometry before dispatch.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define PTR device
#define LOCAL threadgroup
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define ENTRY kernel void q4_op(constant Q4Args& a [[buffer(0)]], uint i [[thread_position_in_threadgroup]], uint b [[threadgroup_position_in_grid]])
#else
#define PTR
#define LOCAL __shared__
#define SYNC __syncthreads()
#define ENTRY __global__ void q4_op(Q4Args a)
#endif
struct Q4Args {
    PTR float *x, *y, *z, *w, *u, *v;
    int op, n;
};
ENTRY {
#ifndef __METAL_VERSION__
    unsigned i = threadIdx.x, b = blockIdx.x;
#endif
    LOCAL float tmp[256];
    const unsigned h = b % 4, t = b / 4, base = b * 2048;
    if (a.op == 0 || a.op == 4) {
        // Independent RMS per stream. The learned scale differs across streams.
        float sum = 0;
        for (unsigned j=i;j<2048;j+=256) {
            float x=a.x[base+j];
            sum += x * (a.op==0 ? x : a.y[base+j]);
        }
        tmp[i]=sum;
        SYNC;
        for (unsigned d=128;d;d/=2) {
            if (i<d) tmp[i]+=tmp[i+d];
            SYNC;
        }
        if (a.op==0) {
            float s=1.f/sqrt(tmp[0]/2048.f+1.e-6f);
            for (unsigned j=i;j<2048;j+=256) a.z[base+j]=a.x[base+j]*s*a.y[h*2048+j];
        } else {
            float s=tmp[0]/sqrt(2048.f);
            float g=s==0 ? 0 : copysign(sqrt(fmax(fabs(s),1.e-6f)),s);
            for (unsigned j=i;j<2048;j+=256) a.z[base+j]=a.w[t*2048+j]/(1.f+exp(-g));
        }
    } else if (a.op==1) {
        float x=.25f*a.x[b*256+i];
        a.x[b*256+i]=x/(1.f+exp(-x));
    } else if (a.op==2) {
        for (unsigned j=i;j<2048;j+=256) {
            float s=0;
            for (unsigned k=0;k<4;++k) {
                unsigned p=b*8192+k*2048+j;
                s+=a.x[p]/(1.f+exp(-a.y[p]));
            }
            a.z[b*2048+j]=.25f*s;
        }
    } else if (a.op==3) {
        float s=2.f/(1.f+exp(-.25f*a.y[b]));
        for (unsigned j=i;j<2048;j+=256) a.x[base+j]+=s*a.z[t*2048+j];
    } else if (a.op==5) {
        // Dilated causal convolution. Each lane owns its channel's nine samples.
        unsigned j=b*256+i;
        for (int r=0;r<a.n;++r) {
            float sum=a.w[4*j+3]*a.y[r*8192+j];
            for (int k=0;k<3;++k) sum+=a.w[4*j+k]*a.u[3*k*8192+j];
            for (int k=0;k<8;++k) a.u[k*8192+j]=a.u[(k+1)*8192+j];
            a.u[8*8192+j]=a.y[r*8192+j];
            a.x[r*8192+j]+=a.z[r*8192+j]+sum/(1.f+exp(-sum));
        }
    }
}
