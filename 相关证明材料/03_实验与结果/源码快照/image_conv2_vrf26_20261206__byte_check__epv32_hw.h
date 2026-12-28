
#ifndef MOCK_EPV_H
#define MOCK_EPV_H
#include <stdint.h>
#include <string.h>
#define EPV_SVB_TAIL 16
#define EPV_SVB_HAS_TAIL(name,n) _Static_assert(sizeof(name)>=(n)+16,"tail");
#define EPV_SVB_BUF(name,n) int8_t name[(n)+16]; EPV_SVB_HAS_TAIL(name,n)
#define VCFG_S(s) (s)
#define VCFG_RND 0x10000
#define VCFG_RB(rb) (((rb)&255)<<8)
static uint8_t mock_v[26][16];
static int mock_shift, mock_rb;
static inline void epv_cfg(int c) { mock_shift=c&31; mock_rb=(c>>8)&255; if(mock_rb>=128) mock_rb-=256; }
static inline void epv_lvb(int vd,uint32_t off,uintptr_t addr) { if(vd<0||vd>=26) __builtin_trap(); memcpy(mock_v[vd],(const void *)(addr+off),16); }
static inline void epv_svb(int vs,uint32_t off,uintptr_t addr) { if(vs<0||vs>=26) __builtin_trap(); memcpy((void *)(uintptr_t)(addr+off),mock_v[vs],16); }
static inline void epv_mvx(int vd,uint32_t v) { if(vd<0||vd>=26) __builtin_trap(); for(int j=0;j<4;++j) memcpy(mock_v[vd]+4*j,&v,4); }
#define epv_xmv(rd,vs) do { if((vs)<0||(vs)>=26) __builtin_trap(); memcpy(&(rd),mock_v[vs],4); } while (0)
static inline int32_t mock_i32(const uint8_t *p) { int32_t v; memcpy(&v,p,4); return v; }
static inline void mock_put_i32(uint8_t *p,int32_t v) { memcpy(p,&v,4); }
static inline void epv_vmac4(int d,int a,int b) { for(int j=0;j<4;++j) { int32_t v=mock_i32(mock_v[d]+4*j); for(int m=0;m<4;++m) v+=(int32_t)(int8_t)mock_v[a][4*j+m]*(int8_t)mock_v[b][4*j+m]; mock_put_i32(mock_v[d]+4*j,v); } }
static inline void epv_vmac4s(int d,uint32_t a,int b) { uint8_t av[16]; for(int j=0;j<4;++j) memcpy(av+4*j,&a,4); for(int j=0;j<4;++j){int32_t v=mock_i32(mock_v[d]+4*j);for(int m=0;m<4;++m)v+=(int32_t)(int8_t)av[4*j+m]*(int8_t)mock_v[b][4*j+m];mock_put_i32(mock_v[d]+4*j,v);} }
static inline void epv_vreq4(int d,int a,int b) { for(int j=0;j<4;++j) { int64_t t=((int64_t)mock_i32(mock_v[a]+4*j)*(int64_t)mock_i32(mock_v[b]+4*j)+(1LL<<30))>>31; if(mock_shift) t+=1LL<<(mock_shift-1); t>>=mock_shift; t+=mock_rb; mock_v[d][j]=(uint8_t)(int8_t)(t>127?127:(t< -128?-128:t)); } }
static inline void epv_vreq4_relu(int d,int a,int b) { epv_vreq4(d,a,b);for(int j=0;j<16;++j)if((int8_t)mock_v[d][j]<0)mock_v[d][j]=0; }
static inline void epv_vrelu8(int d,int a) { for(int j=0;j<16;++j) { int v=(int8_t)mock_v[a][j]; mock_v[d][j]=(uint8_t)(v>0?v:0); } }
static inline void epv_vmax8(int d,int a,int b) { for(int j=0;j<16;++j) { int x=(int8_t)mock_v[a][j],y=(int8_t)mock_v[b][j]; mock_v[d][j]=(uint8_t)(x>y?x:y); } }
#endif
