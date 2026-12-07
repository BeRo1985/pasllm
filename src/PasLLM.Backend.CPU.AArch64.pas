(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Backend.CPU.AArch64;
{$i PasLLM.inc}

interface

uses PasLLM.Types;

// AArch64 kernels with baseline Advanced SIMD (NEON), which every AArch64 CPU has. The assembler reader of FPC accepts
// only instructions whose vector operands all share one arrangement, so the widening and narrowing instructions are
// built from shifts within one lane size: sign extension through "shl" and "sshr", accumulation into wider lanes
// through "ssra", narrowing through "uzp1", fp16 to fp32 through the scalar "fcvt" or through bit operations. The
// *DotProd kernels use SDOT (FEAT_DotProd) and need AArch64HasDotProduct.
{$ifdef cpuaarch64}
function AArch64HasDotProduct:Boolean;
function AArch64DotProductQ40Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ40NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ41NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ42NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ43NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ80Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductBF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductF32Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ40Q80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ40NLQ80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ41NLQ80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ42NLQ80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ43NLQ80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
function AArch64DotProductQ80Q80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat;
procedure AArch64QuantizeQ80(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32);
procedure AArch64RMSNorm(const aO,aX,aWeight:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
procedure AArch64RMSNormNoWeights(const aO,aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
procedure AArch64AddFloats(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt);
procedure AArch64AddFloatsWithFactor(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat);
procedure AArch64SoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMInt32);
procedure AArch64DoSwiGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
procedure AArch64DoGEGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
procedure AArch64CachedRoPESingleHeadInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32);
procedure AArch64CachedRoPESingleHeadNonInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32);
procedure AArch64Attention(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32);
{$endif}

implementation

{$ifdef cpuaarch64}
// Constants of the vectorized exp: clamp range, range reduction by ln(2) in two parts, the polynomial of exp on
// [-ln(2)/2,ln(2)/2] (Cephes expf) and 1.0, whose bits are also the exponent bias 127 shl 23. The upper clamp keeps
// the power of two at 2^127, below the lower clamp the result is zero.
const AArch64ExpConstants:array[0..11] of TPasLLMUInt32=
       (
        TPasLLMUInt32($42b00f34), // 127*ln(2), upper clamp
        TPasLLMUInt32($c2aeac50), // -126*ln(2), lower clamp
        TPasLLMUInt32($3fb8aa3b), // log2(e)
        TPasLLMUInt32($3f318000), // ln(2), upper part 0.693359375
        TPasLLMUInt32($b95e8083), // ln(2), lower part -2.12194440e-4, subtracted as well
        TPasLLMUInt32($39506967), // 1.9875691500e-4
        TPasLLMUInt32($3ab743ce), // 1.3981999507e-3
        TPasLLMUInt32($3c088908), // 8.3334519073e-3
        TPasLLMUInt32($3d2aa9c1), // 4.1665795894e-2
        TPasLLMUInt32($3e2aaaaa), // 1.6666665459e-1
        TPasLLMUInt32($3f000000), // 5.0000001201e-1
        TPasLLMUInt32($3f800000) // 1.0
       );

      // Values of the nibbles of Q40NL, the same as Q40NLLookUpTable
      AArch64Q40NLValues:array[0..15] of TPasLLMInt8=(-127,-127,-101,-78,-57,-39,-23,-10,0,10,23,39,57,78,101,127);

      // Values of the nibbles of Q41NL, the same as Q41NLLookUpTable
      AArch64Q41NLValues:array[0..15] of TPasLLMInt8=(-127,-127,-93,-65,-41,-23,-10,-3,0,3,10,23,41,65,93,127);

{$if defined(linux) or defined(android)}
// Value of the auxiliary vector of the process, from the C library
function getauxval(aType:TPasLLMUInt64):TPasLLMUInt64; cdecl; external 'c' name 'getauxval';
{$elseif defined(darwin)}
// System value by name, from the C library
function sysctlbyname(aName:PAnsiChar;aOldValue:Pointer;aOldLength:PPasLLMPtrUInt;aNewValue:Pointer;aNewLength:TPasLLMPtrUInt):TPasLLMInt32; cdecl; external 'c' name 'sysctlbyname';
{$ifend}

// True when the CPU has the dot product instructions SDOT and UDOT (FEAT_DotProd): on Linux and Android the bit
// HWCAP_ASIMDDP of AT_HWCAP in the auxiliary vector, on macOS hw.optional.arm.FEAT_DotProd, elsewhere false
function AArch64HasDotProduct:Boolean;
{$if defined(linux) or defined(android)}
const AT_HWCAP=16;
      HWCAP_ASIMDDP=TPasLLMUInt64(1) shl 20;
begin
 result:=(getauxval(AT_HWCAP) and HWCAP_ASIMDDP)<>0;
end;
{$elseif defined(darwin)}
var Value:TPasLLMInt32;
    Size:TPasLLMPtrUInt;
begin
 Value:=0;
 Size:=SizeOf(Value);
 result:=(sysctlbyname('hw.optional.arm.FEAT_DotProd',@Value,@Size,nil,0)=0) and (Value<>0);
end;
{$else}
begin
 result:=false;
end;
{$ifend}

// Dot product of Q40 weights (16 bytes of nibbles and a fp16 scale per group of 32, byte j holds the weights 2j in the
// low and 2j+1 in the high nibble, value nibble-8) and Q80 activations (32 int8 and a fp16 scale per group)
function AArch64DotProductQ40Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Nibble mask, zero and the nibble bias 8 in 16-bit lanes
 movi v24.16b,#15
 movi v25.16b,#0
 movi v26.8h,#8

.LLoop:

 // Load the nibbles, the activations and both scales
 ld1 {v1.16b},[x0],#16
 ldrh w9,[x0],#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Widen the bytes 0..7 and 8..15 into 16-bit lanes and split them into the signed even and odd weights
 zip1 v5.16b,v1.16b,v25.16b
 zip2 v6.16b,v1.16b,v25.16b
 and v7.16b,v5.16b,v24.16b
 ushr v16.8h,v5.8h,#4
 and v17.16b,v6.16b,v24.16b
 ushr v18.8h,v6.8h,#4
 sub v7.8h,v7.8h,v26.8h
 sub v16.8h,v16.8h,v26.8h
 sub v17.8h,v17.8h,v26.8h
 sub v18.8h,v18.8h,v26.8h

 // Sign-extend the even and the odd activations into 16-bit lanes
 shl v19.8h,v3.8h,#8
 sshr v19.8h,v19.8h,#8
 sshr v20.8h,v3.8h,#8
 shl v21.8h,v4.8h,#8
 sshr v21.8h,v21.8h,#8
 sshr v22.8h,v4.8h,#8

 // Products, four per 16-bit lane, at most 4*8*128 in magnitude
 mul v23.8h,v7.8h,v19.8h
 mla v23.8h,v16.8h,v20.8h
 mla v23.8h,v17.8h,v21.8h
 mla v23.8h,v18.8h,v22.8h

 // Sign-extend the 16-bit sums into 32-bit lanes and sum them
 sshr v27.4s,v23.4s,#16
 shl v28.4s,v23.4s,#16
 ssra v27.4s,v28.4s,#16
 addv s27,v27.4s
 scvtf s27,s27

 // Add the group sum times both scales to the result
 fmov s29,w9
 fcvt s29,h29
 fmov s30,w10
 fcvt s30,h30
 fmul s29,s29,s30
 fmadd s0,s27,s29,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q40NL weights (the layout of Q40, the nibbles index Q40NLLookUpTable, scaled by 1/127) and Q80
// activations
function AArch64DotProductQ40NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Value table, nibble mask and 1/127
 adrp x9,AArch64Q40NLValues@PAGE
 add x9,x9,AArch64Q40NLValues@PAGEOFF
 ld1 {v24.16b},[x9]
 movi v25.16b,#15
 movz w9,#0x0204
 movk w9,#0x3c01,lsl #16
 fmov s26,w9

.LLoop:

 // Load the nibbles, the activations and both scales
 ld1 {v1.16b},[x0],#16
 ldrh w9,[x0],#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Look up the values of the low (even weights) and the high (odd weights) nibbles
 and v5.16b,v1.16b,v25.16b
 ushr v6.16b,v1.16b,#4
 tbl v5.16b,{v24.16b},v5.16b
 tbl v6.16b,{v24.16b},v6.16b

 // Sign-extend the values of the bytes 0..7 and 8..15 into 16-bit lanes
 zip1 v7.16b,v5.16b,v5.16b
 sshr v7.8h,v7.8h,#8
 zip1 v16.16b,v6.16b,v6.16b
 sshr v16.8h,v16.8h,#8
 zip2 v17.16b,v5.16b,v5.16b
 sshr v17.8h,v17.8h,#8
 zip2 v18.16b,v6.16b,v6.16b
 sshr v18.8h,v18.8h,#8

 // Sign-extend the even and the odd activations into 16-bit lanes
 shl v19.8h,v3.8h,#8
 sshr v19.8h,v19.8h,#8
 sshr v20.8h,v3.8h,#8
 shl v21.8h,v4.8h,#8
 sshr v21.8h,v21.8h,#8
 sshr v22.8h,v4.8h,#8

 // Products, two per 16-bit lane, at most 2*127*128 in magnitude
 mul v23.8h,v7.8h,v19.8h
 mla v23.8h,v16.8h,v20.8h
 mul v27.8h,v17.8h,v21.8h
 mla v27.8h,v18.8h,v22.8h

 // Sign-extend the 16-bit sums into 32-bit lanes and sum them
 sshr v28.4s,v23.4s,#16
 shl v29.4s,v23.4s,#16
 ssra v28.4s,v29.4s,#16
 ssra v28.4s,v27.4s,#16
 shl v29.4s,v27.4s,#16
 ssra v28.4s,v29.4s,#16
 addv s28,v28.4s
 scvtf s28,s28

 // Add the group sum times both scales and 1/127 to the result
 fmov s30,w9
 fcvt s30,h30
 fmov s31,w10
 fcvt s31,h31
 fmul s30,s30,s31
 fmul s30,s30,s26
 fmadd s0,s28,s30,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q41NL weights (the layout of Q40, the nibbles index Q41NLLookUpTable, scaled by 1/127) and Q80
// activations
function AArch64DotProductQ41NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Value table, nibble mask and 1/127
 adrp x9,AArch64Q41NLValues@PAGE
 add x9,x9,AArch64Q41NLValues@PAGEOFF
 ld1 {v24.16b},[x9]
 movi v25.16b,#15
 movz w9,#0x0204
 movk w9,#0x3c01,lsl #16
 fmov s26,w9

.LLoop:

 // Load the nibbles, the activations and both scales
 ld1 {v1.16b},[x0],#16
 ldrh w9,[x0],#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Look up the values of the low (even weights) and the high (odd weights) nibbles
 and v5.16b,v1.16b,v25.16b
 ushr v6.16b,v1.16b,#4
 tbl v5.16b,{v24.16b},v5.16b
 tbl v6.16b,{v24.16b},v6.16b

 // Sign-extend the values of the bytes 0..7 and 8..15 into 16-bit lanes
 zip1 v7.16b,v5.16b,v5.16b
 sshr v7.8h,v7.8h,#8
 zip1 v16.16b,v6.16b,v6.16b
 sshr v16.8h,v16.8h,#8
 zip2 v17.16b,v5.16b,v5.16b
 sshr v17.8h,v17.8h,#8
 zip2 v18.16b,v6.16b,v6.16b
 sshr v18.8h,v18.8h,#8

 // Sign-extend the even and the odd activations into 16-bit lanes
 shl v19.8h,v3.8h,#8
 sshr v19.8h,v19.8h,#8
 sshr v20.8h,v3.8h,#8
 shl v21.8h,v4.8h,#8
 sshr v21.8h,v21.8h,#8
 sshr v22.8h,v4.8h,#8

 // Products, two per 16-bit lane, at most 2*127*128 in magnitude
 mul v23.8h,v7.8h,v19.8h
 mla v23.8h,v16.8h,v20.8h
 mul v27.8h,v17.8h,v21.8h
 mla v27.8h,v18.8h,v22.8h

 // Sign-extend the 16-bit sums into 32-bit lanes and sum them
 sshr v28.4s,v23.4s,#16
 shl v29.4s,v23.4s,#16
 ssra v28.4s,v29.4s,#16
 ssra v28.4s,v27.4s,#16
 shl v29.4s,v27.4s,#16
 ssra v28.4s,v29.4s,#16
 addv s28,v28.4s
 scvtf s28,s28

 // Add the group sum times both scales and 1/127 to the result
 fmov s30,w9
 fcvt s30,h30
 fmov s31,w10
 fcvt s31,h31
 fmul s30,s30,s31
 fmul s30,s30,s26
 fmadd s0,s28,s30,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q42NL weights (16 bytes of nibbles, a fp8 E5M2 scale and an int8 curve per group) and Q80
// activations. A nibble decodes to u*(1-c)+(|u|*u*c) with u=k/7, k=nibble-8 and c=curve/127, so the group sum is
// ((1-c)*sum(k*x)/7)+(c*sum(k*|k|*x)/49), both sums are exact integer dot products.
function AArch64DotProductQ42NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Nibble mask, zero, the nibble bias 8 in 16-bit lanes, 1/127, 1/7, 1/49 and 1.0
 movi v24.16b,#15
 movi v25.16b,#0
 movi v26.8h,#8
 movz w9,#0x0204
 movk w9,#0x3c01,lsl #16
 fmov s27,w9
 movz w9,#0x4925
 movk w9,#0x3e12,lsl #16
 fmov s28,w9
 movz w9,#0x2f05
 movk w9,#0x3ca7,lsl #16
 fmov s2,w9
 movz w9,#0x3f80,lsl #16
 fmov s29,w9

.LLoop:

 // Load the nibbles, the fp8 scale, the curve, the activations and their scale
 ld1 {v1.16b},[x0],#16
 ldrb w9,[x0]
 ldrsb w11,[x0,#1]
 add x0,x0,#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Widen the bytes 0..7 and 8..15 into 16-bit lanes and split them into the signed even and odd values k
 zip1 v5.16b,v1.16b,v25.16b
 zip2 v6.16b,v1.16b,v25.16b
 and v7.16b,v5.16b,v24.16b
 ushr v16.8h,v5.8h,#4
 and v17.16b,v6.16b,v24.16b
 ushr v18.8h,v6.8h,#4
 sub v7.8h,v7.8h,v26.8h
 sub v16.8h,v16.8h,v26.8h
 sub v17.8h,v17.8h,v26.8h
 sub v18.8h,v18.8h,v26.8h

 // Sign-extend the even and the odd activations into 16-bit lanes
 shl v19.8h,v3.8h,#8
 sshr v19.8h,v19.8h,#8
 sshr v20.8h,v3.8h,#8
 shl v21.8h,v4.8h,#8
 sshr v21.8h,v21.8h,#8
 sshr v22.8h,v4.8h,#8

 // Products k*x, four per 16-bit lane, at most 4*8*128 in magnitude
 mul v23.8h,v7.8h,v19.8h
 mla v23.8h,v16.8h,v20.8h
 mla v23.8h,v17.8h,v21.8h
 mla v23.8h,v18.8h,v22.8h

 // k*|k|
 abs v5.8h,v7.8h
 mul v7.8h,v7.8h,v5.8h
 abs v5.8h,v16.8h
 mul v16.8h,v16.8h,v5.8h
 abs v5.8h,v17.8h
 mul v17.8h,v17.8h,v5.8h
 abs v5.8h,v18.8h
 mul v18.8h,v18.8h,v5.8h

 // Products k*|k|*x, two per 16-bit lane, at most 2*64*128 in magnitude
 mul v30.8h,v7.8h,v19.8h
 mla v30.8h,v16.8h,v20.8h
 mul v31.8h,v17.8h,v21.8h
 mla v31.8h,v18.8h,v22.8h

 // Sign-extend the 16-bit sums into 32-bit lanes and sum them, sum(k*x) in s5 and sum(k*|k|*x) in s6
 sshr v5.4s,v23.4s,#16
 shl v7.4s,v23.4s,#16
 ssra v5.4s,v7.4s,#16
 sshr v6.4s,v30.4s,#16
 shl v7.4s,v30.4s,#16
 ssra v6.4s,v7.4s,#16
 ssra v6.4s,v31.4s,#16
 shl v7.4s,v31.4s,#16
 ssra v6.4s,v7.4s,#16
 addv s5,v5.4s
 scvtf s5,s5
 addv s6,v6.4s
 scvtf s6,s6

 // Both scales, the fp8 E5M2 scale is the upper byte of a fp16
 lsl w9,w9,#8
 fmov s7,w9
 fcvt s7,h7
 fmov s16,w10
 fcvt s16,h16
 fmul s7,s7,s16

 // Add ((1-c)*sum(k*x)/7)+(c*sum(k*|k|*x)/49) times both scales to the result
 scvtf s16,w11
 fmul s16,s16,s27
 fsub s17,s29,s16
 fmul s17,s17,s28
 fmul s16,s16,s2
 fmul s5,s5,s17
 fmadd s5,s6,s16,s5
 fmadd s0,s5,s7,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q43NL weights (16 bytes of nibbles, a fp16 scale and an int8 curve per group, decoded like Q42NL) and
// Q80 activations
function AArch64DotProductQ43NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Nibble mask, zero, the nibble bias 8 in 16-bit lanes, 1/127, 1/7, 1/49 and 1.0
 movi v24.16b,#15
 movi v25.16b,#0
 movi v26.8h,#8
 movz w9,#0x0204
 movk w9,#0x3c01,lsl #16
 fmov s27,w9
 movz w9,#0x4925
 movk w9,#0x3e12,lsl #16
 fmov s28,w9
 movz w9,#0x2f05
 movk w9,#0x3ca7,lsl #16
 fmov s2,w9
 movz w9,#0x3f80,lsl #16
 fmov s29,w9

.LLoop:

 // Load the nibbles, the fp16 scale, the curve, the activations and their scale
 ld1 {v1.16b},[x0],#16
 ldrh w9,[x0]
 ldrsb w11,[x0,#2]
 add x0,x0,#3
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Widen the bytes 0..7 and 8..15 into 16-bit lanes and split them into the signed even and odd values k
 zip1 v5.16b,v1.16b,v25.16b
 zip2 v6.16b,v1.16b,v25.16b
 and v7.16b,v5.16b,v24.16b
 ushr v16.8h,v5.8h,#4
 and v17.16b,v6.16b,v24.16b
 ushr v18.8h,v6.8h,#4
 sub v7.8h,v7.8h,v26.8h
 sub v16.8h,v16.8h,v26.8h
 sub v17.8h,v17.8h,v26.8h
 sub v18.8h,v18.8h,v26.8h

 // Sign-extend the even and the odd activations into 16-bit lanes
 shl v19.8h,v3.8h,#8
 sshr v19.8h,v19.8h,#8
 sshr v20.8h,v3.8h,#8
 shl v21.8h,v4.8h,#8
 sshr v21.8h,v21.8h,#8
 sshr v22.8h,v4.8h,#8

 // Products k*x, four per 16-bit lane, at most 4*8*128 in magnitude
 mul v23.8h,v7.8h,v19.8h
 mla v23.8h,v16.8h,v20.8h
 mla v23.8h,v17.8h,v21.8h
 mla v23.8h,v18.8h,v22.8h

 // k*|k|
 abs v5.8h,v7.8h
 mul v7.8h,v7.8h,v5.8h
 abs v5.8h,v16.8h
 mul v16.8h,v16.8h,v5.8h
 abs v5.8h,v17.8h
 mul v17.8h,v17.8h,v5.8h
 abs v5.8h,v18.8h
 mul v18.8h,v18.8h,v5.8h

 // Products k*|k|*x, two per 16-bit lane, at most 2*64*128 in magnitude
 mul v30.8h,v7.8h,v19.8h
 mla v30.8h,v16.8h,v20.8h
 mul v31.8h,v17.8h,v21.8h
 mla v31.8h,v18.8h,v22.8h

 // Sign-extend the 16-bit sums into 32-bit lanes and sum them, sum(k*x) in s5 and sum(k*|k|*x) in s6
 sshr v5.4s,v23.4s,#16
 shl v7.4s,v23.4s,#16
 ssra v5.4s,v7.4s,#16
 sshr v6.4s,v30.4s,#16
 shl v7.4s,v30.4s,#16
 ssra v6.4s,v7.4s,#16
 ssra v6.4s,v31.4s,#16
 shl v7.4s,v31.4s,#16
 ssra v6.4s,v7.4s,#16
 addv s5,v5.4s
 scvtf s5,s5
 addv s6,v6.4s
 scvtf s6,s6

 // Both scales
 fmov s7,w9
 fcvt s7,h7
 fmov s16,w10
 fcvt s16,h16
 fmul s7,s7,s16

 // Add ((1-c)*sum(k*x)/7)+(c*sum(k*|k|*x)/49) times both scales to the result
 scvtf s16,w11
 fmul s16,s16,s27
 fsub s17,s29,s16
 fmul s17,s17,s28
 fmul s16,s16,s2
 fmul s5,s5,s17
 fmadd s5,s6,s16,s5
 fmadd s0,s5,s7,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q80 weights and Q80 activations, both 32 int8 values and a fp16 scale per group
function AArch64DotProductQ80Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

.LLoop:

 // Load the weights, the activations and both scales
 ld1 {v1.16b,v2.16b},[x0],#32
 ldrh w9,[x0],#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Sign-extend the even and the odd bytes into 16-bit lanes
 shl v5.8h,v1.8h,#8
 sshr v5.8h,v5.8h,#8
 sshr v6.8h,v1.8h,#8
 shl v7.8h,v3.8h,#8
 sshr v7.8h,v7.8h,#8
 sshr v16.8h,v3.8h,#8
 shl v17.8h,v2.8h,#8
 sshr v17.8h,v17.8h,#8
 sshr v18.8h,v2.8h,#8
 shl v19.8h,v4.8h,#8
 sshr v19.8h,v19.8h,#8
 sshr v20.8h,v4.8h,#8

 // Products, one per 16-bit lane, at most 128*128 in magnitude
 mul v5.8h,v5.8h,v7.8h
 mul v6.8h,v6.8h,v16.8h
 mul v17.8h,v17.8h,v19.8h
 mul v18.8h,v18.8h,v20.8h

 // Sign-extend the products into 32-bit lanes and sum them
 sshr v21.4s,v5.4s,#16
 shl v22.4s,v5.4s,#16
 ssra v21.4s,v22.4s,#16
 ssra v21.4s,v6.4s,#16
 shl v22.4s,v6.4s,#16
 ssra v21.4s,v22.4s,#16
 ssra v21.4s,v17.4s,#16
 shl v22.4s,v17.4s,#16
 ssra v21.4s,v22.4s,#16
 ssra v21.4s,v18.4s,#16
 shl v22.4s,v18.4s,#16
 ssra v21.4s,v22.4s,#16
 addv s21,v21.4s
 scvtf s21,s21

 // Add the group sum times both scales to the result
 fmov s22,w9
 fcvt s22,h22
 fmov s23,w10
 fcvt s23,h23
 fmul s22,s22,s23
 fmadd s0,s21,s22,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of BF16 weights and Q80 activations. Lane j of the de-interleaved register r holds the weight and the
// activation 4j+r, the even and the odd lanes j then give the 32-bit lanes.
function AArch64DotProductBF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Vector result in v0, count of groups in w2
 movi v0.4s,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Mask of the upper halves of the 32-bit lanes
 movi v24.2d,#0xffff0000ffff0000

.LLoop:

 // Load and de-interleave the weights and the activations, load the activation scale
 ld4 {v1.8h,v2.8h,v3.8h,v4.8h},[x0],#64
 ld4 {v16.8b,v17.8b,v18.8b,v19.8b},[x1],#32
 ldrh w10,[x1],#2
 movi v28.4s,#0
 movi v29.4s,#0

 // Activations r, 8+r, 16+r, 24+r and 4+r, 12+r, 20+r, 28+r times their weights, for r=0
 zip1 v20.16b,v16.16b,v16.16b
 sshr v20.8h,v20.8h,#8
 shl v21.4s,v20.4s,#16
 sshr v21.4s,v21.4s,#16
 scvtf v21.4s,v21.4s
 sshr v20.4s,v20.4s,#16
 scvtf v20.4s,v20.4s
 shl v22.4s,v1.4s,#16
 and v23.16b,v1.16b,v24.16b
 fmla v28.4s,v22.4s,v21.4s
 fmla v29.4s,v23.4s,v20.4s

 // The same for r=1
 zip1 v20.16b,v17.16b,v17.16b
 sshr v20.8h,v20.8h,#8
 shl v21.4s,v20.4s,#16
 sshr v21.4s,v21.4s,#16
 scvtf v21.4s,v21.4s
 sshr v20.4s,v20.4s,#16
 scvtf v20.4s,v20.4s
 shl v22.4s,v2.4s,#16
 and v23.16b,v2.16b,v24.16b
 fmla v28.4s,v22.4s,v21.4s
 fmla v29.4s,v23.4s,v20.4s

 // The same for r=2
 zip1 v20.16b,v18.16b,v18.16b
 sshr v20.8h,v20.8h,#8
 shl v21.4s,v20.4s,#16
 sshr v21.4s,v21.4s,#16
 scvtf v21.4s,v21.4s
 sshr v20.4s,v20.4s,#16
 scvtf v20.4s,v20.4s
 shl v22.4s,v3.4s,#16
 and v23.16b,v3.16b,v24.16b
 fmla v28.4s,v22.4s,v21.4s
 fmla v29.4s,v23.4s,v20.4s

 // The same for r=3
 zip1 v20.16b,v19.16b,v19.16b
 sshr v20.8h,v20.8h,#8
 shl v21.4s,v20.4s,#16
 sshr v21.4s,v21.4s,#16
 scvtf v21.4s,v21.4s
 sshr v20.4s,v20.4s,#16
 scvtf v20.4s,v20.4s
 shl v22.4s,v4.4s,#16
 and v23.16b,v4.16b,v24.16b
 fmla v28.4s,v22.4s,v21.4s
 fmla v29.4s,v23.4s,v20.4s

 // Add the group sums times the activation scale to the result
 fadd v28.4s,v28.4s,v29.4s
 fmov s30,w10
 fcvt s30,h30
 fmov w10,s30
 dup v30.4s,w10
 fmla v0.4s,v28.4s,v30.4s

 subs w2,w2,#1
 b.ne .LLoop

 // Sum the lanes
 ext v1.16b,v0.16b,v0.16b,#8
 fadd v0.4s,v0.4s,v1.4s
 ext v1.16b,v0.16b,v0.16b,#4
 fadd v0.4s,v0.4s,v1.4s

.LExit:
end;

// Dot product of F16 weights and Q80 activations, laid out like the BF16 version. A fp16 value h becomes the fp32 bits
// sign or ((h and $7fff) shl 13), times 2^112, which is exact for zero, subnormal and normal values, infinity and NaN
// get the fp32 exponent field back afterwards.
function AArch64DotProductF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Vector result in v0, count of groups in w2
 movi v0.4s,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Masks of the shifted sign, exponent and mantissa ($8fffe000) and of the shifted fp16 exponent ($0f800000), 2^112
 // and the fp32 exponent field ($7f800000)
 movz w9,#0xe000
 movk w9,#0x8fff,lsl #16
 dup v24.4s,w9
 movz w9,#0x0f80,lsl #16
 dup v25.4s,w9
 movz w9,#0x7780,lsl #16
 dup v26.4s,w9
 movz w9,#0x7f80,lsl #16
 dup v27.4s,w9

.LLoop:

 // Load and de-interleave the weights and the activations, load the activation scale
 ld4 {v1.8h,v2.8h,v3.8h,v4.8h},[x0],#64
 ld4 {v16.8b,v17.8b,v18.8b,v19.8b},[x1],#32
 ldrh w10,[x1],#2
 movi v28.4s,#0
 movi v29.4s,#0

 // Activations r, 8+r, 16+r, 24+r and 4+r, 12+r, 20+r, 28+r times their weights, for r=0
 zip1 v20.16b,v16.16b,v16.16b
 sshr v20.8h,v20.8h,#8
 shl v21.4s,v20.4s,#16
 sshr v21.4s,v21.4s,#16
 scvtf v21.4s,v21.4s
 sshr v20.4s,v20.4s,#16
 scvtf v20.4s,v20.4s
 shl v22.4s,v1.4s,#16
 sshr v22.4s,v22.4s,#3
 and v22.16b,v22.16b,v24.16b
 and v23.16b,v22.16b,v25.16b
 cmeq v23.4s,v23.4s,v25.4s
 fmul v22.4s,v22.4s,v26.4s
 and v23.16b,v23.16b,v27.16b
 orr v22.16b,v22.16b,v23.16b
 fmla v28.4s,v22.4s,v21.4s
 sshr v22.4s,v1.4s,#3
 and v22.16b,v22.16b,v24.16b
 and v23.16b,v22.16b,v25.16b
 cmeq v23.4s,v23.4s,v25.4s
 fmul v22.4s,v22.4s,v26.4s
 and v23.16b,v23.16b,v27.16b
 orr v22.16b,v22.16b,v23.16b
 fmla v29.4s,v22.4s,v20.4s

 // The same for r=1
 zip1 v20.16b,v17.16b,v17.16b
 sshr v20.8h,v20.8h,#8
 shl v21.4s,v20.4s,#16
 sshr v21.4s,v21.4s,#16
 scvtf v21.4s,v21.4s
 sshr v20.4s,v20.4s,#16
 scvtf v20.4s,v20.4s
 shl v22.4s,v2.4s,#16
 sshr v22.4s,v22.4s,#3
 and v22.16b,v22.16b,v24.16b
 and v23.16b,v22.16b,v25.16b
 cmeq v23.4s,v23.4s,v25.4s
 fmul v22.4s,v22.4s,v26.4s
 and v23.16b,v23.16b,v27.16b
 orr v22.16b,v22.16b,v23.16b
 fmla v28.4s,v22.4s,v21.4s
 sshr v22.4s,v2.4s,#3
 and v22.16b,v22.16b,v24.16b
 and v23.16b,v22.16b,v25.16b
 cmeq v23.4s,v23.4s,v25.4s
 fmul v22.4s,v22.4s,v26.4s
 and v23.16b,v23.16b,v27.16b
 orr v22.16b,v22.16b,v23.16b
 fmla v29.4s,v22.4s,v20.4s

 // The same for r=2
 zip1 v20.16b,v18.16b,v18.16b
 sshr v20.8h,v20.8h,#8
 shl v21.4s,v20.4s,#16
 sshr v21.4s,v21.4s,#16
 scvtf v21.4s,v21.4s
 sshr v20.4s,v20.4s,#16
 scvtf v20.4s,v20.4s
 shl v22.4s,v3.4s,#16
 sshr v22.4s,v22.4s,#3
 and v22.16b,v22.16b,v24.16b
 and v23.16b,v22.16b,v25.16b
 cmeq v23.4s,v23.4s,v25.4s
 fmul v22.4s,v22.4s,v26.4s
 and v23.16b,v23.16b,v27.16b
 orr v22.16b,v22.16b,v23.16b
 fmla v28.4s,v22.4s,v21.4s
 sshr v22.4s,v3.4s,#3
 and v22.16b,v22.16b,v24.16b
 and v23.16b,v22.16b,v25.16b
 cmeq v23.4s,v23.4s,v25.4s
 fmul v22.4s,v22.4s,v26.4s
 and v23.16b,v23.16b,v27.16b
 orr v22.16b,v22.16b,v23.16b
 fmla v29.4s,v22.4s,v20.4s

 // The same for r=3
 zip1 v20.16b,v19.16b,v19.16b
 sshr v20.8h,v20.8h,#8
 shl v21.4s,v20.4s,#16
 sshr v21.4s,v21.4s,#16
 scvtf v21.4s,v21.4s
 sshr v20.4s,v20.4s,#16
 scvtf v20.4s,v20.4s
 shl v22.4s,v4.4s,#16
 sshr v22.4s,v22.4s,#3
 and v22.16b,v22.16b,v24.16b
 and v23.16b,v22.16b,v25.16b
 cmeq v23.4s,v23.4s,v25.4s
 fmul v22.4s,v22.4s,v26.4s
 and v23.16b,v23.16b,v27.16b
 orr v22.16b,v22.16b,v23.16b
 fmla v28.4s,v22.4s,v21.4s
 sshr v22.4s,v4.4s,#3
 and v22.16b,v22.16b,v24.16b
 and v23.16b,v22.16b,v25.16b
 cmeq v23.4s,v23.4s,v25.4s
 fmul v22.4s,v22.4s,v26.4s
 and v23.16b,v23.16b,v27.16b
 orr v22.16b,v22.16b,v23.16b
 fmla v29.4s,v22.4s,v20.4s

 // Add the group sums times the activation scale to the result
 fadd v28.4s,v28.4s,v29.4s
 fmov s30,w10
 fcvt s30,h30
 fmov w10,s30
 dup v30.4s,w10
 fmla v0.4s,v28.4s,v30.4s

 subs w2,w2,#1
 b.ne .LLoop

 // Sum the lanes
 ext v1.16b,v0.16b,v0.16b,#8
 fadd v0.4s,v0.4s,v1.4s
 ext v1.16b,v0.16b,v0.16b,#4
 fadd v0.4s,v0.4s,v1.4s

.LExit:
end;

// Dot product of F32 weights (32 floats, 128 bytes per group) and Q80 activations. Lane i of the de-interleaved weight
// register r holds the weight 4i+r, byte r of the 32-bit lane i of the activations the activation 4i+r.
function AArch64DotProductF32Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Vector result in v0, count of groups in w2
 movi v0.4s,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

.LLoop:

 // Load and de-interleave the weights, load the activations and their scale
 ld4 {v1.4s,v2.4s,v3.4s,v4.4s},[x0],#64
 ld4 {v16.4s,v17.4s,v18.4s,v19.4s},[x0],#64
 ld1 {v20.16b,v21.16b},[x1],#32
 ldrh w10,[x1],#2

 // Activations 0..15 times their weights
 shl v5.4s,v20.4s,#24
 sshr v5.4s,v5.4s,#24
 scvtf v5.4s,v5.4s
 fmul v23.4s,v1.4s,v5.4s
 shl v6.4s,v20.4s,#16
 sshr v6.4s,v6.4s,#24
 scvtf v6.4s,v6.4s
 fmul v24.4s,v2.4s,v6.4s
 shl v7.4s,v20.4s,#8
 sshr v7.4s,v7.4s,#24
 scvtf v7.4s,v7.4s
 fmla v23.4s,v3.4s,v7.4s
 sshr v22.4s,v20.4s,#24
 scvtf v22.4s,v22.4s
 fmla v24.4s,v4.4s,v22.4s

 // Activations 16..31 times their weights
 shl v5.4s,v21.4s,#24
 sshr v5.4s,v5.4s,#24
 scvtf v5.4s,v5.4s
 fmla v23.4s,v16.4s,v5.4s
 shl v6.4s,v21.4s,#16
 sshr v6.4s,v6.4s,#24
 scvtf v6.4s,v6.4s
 fmla v24.4s,v17.4s,v6.4s
 shl v7.4s,v21.4s,#8
 sshr v7.4s,v7.4s,#24
 scvtf v7.4s,v7.4s
 fmla v23.4s,v18.4s,v7.4s
 sshr v22.4s,v21.4s,#24
 scvtf v22.4s,v22.4s
 fmla v24.4s,v19.4s,v22.4s

 // Add the group sums times the activation scale to the result
 fadd v23.4s,v23.4s,v24.4s
 fmov s25,w10
 fcvt s25,h25
 fmov w10,s25
 dup v25.4s,w10
 fmla v0.4s,v23.4s,v25.4s

 subs w2,w2,#1
 b.ne .LLoop

 // Sum the lanes
 ext v1.16b,v0.16b,v0.16b,#8
 fadd v0.4s,v0.4s,v1.4s
 ext v1.16b,v0.16b,v0.16b,#4
 fadd v0.4s,v0.4s,v1.4s

.LExit:
end;

// Dot product of Q40 weights and Q80 activations with SDOT, for CPUs with AArch64HasDotProduct. The assembler reader of
// FPC does not know SDOT, so every SDOT is encoded with ".long".
function AArch64DotProductQ40Q80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Nibble mask and the nibble bias 8
 movi v24.16b,#15
 movi v26.16b,#8

.LLoop:

 // Load the nibbles, the activations and both scales
 ld1 {v1.16b},[x0],#16
 ldrh w9,[x0],#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Signed weights 0..15 and 16..31, interleaved from the low (even) and the high (odd) nibbles
 and v5.16b,v1.16b,v24.16b
 ushr v6.16b,v1.16b,#4
 sub v5.16b,v5.16b,v26.16b
 sub v6.16b,v6.16b,v26.16b
 zip1 v7.16b,v5.16b,v6.16b
 zip2 v16.16b,v5.16b,v6.16b

 // Integer group sum
 movi v17.4s,#0
 .long 0x4e8394f1 // sdot v17.4s,v7.16b,v3.16b
 .long 0x4e849611 // sdot v17.4s,v16.16b,v4.16b
 addv s17,v17.4s
 scvtf s17,s17

 // Add the group sum times both scales to the result
 fmov s29,w9
 fcvt s29,h29
 fmov s30,w10
 fcvt s30,h30
 fmul s29,s29,s30
 fmadd s0,s17,s29,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q40NL weights and Q80 activations with SDOT, for CPUs with AArch64HasDotProduct
function AArch64DotProductQ40NLQ80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Value table, nibble mask and 1/127
 adrp x9,AArch64Q40NLValues@PAGE
 add x9,x9,AArch64Q40NLValues@PAGEOFF
 ld1 {v24.16b},[x9]
 movi v25.16b,#15
 movz w9,#0x0204
 movk w9,#0x3c01,lsl #16
 fmov s26,w9

.LLoop:

 // Load the nibbles, the activations and both scales
 ld1 {v1.16b},[x0],#16
 ldrh w9,[x0],#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Values of the weights 0..15 and 16..31, interleaved from the low (even) and the high (odd) nibbles
 and v5.16b,v1.16b,v25.16b
 ushr v6.16b,v1.16b,#4
 tbl v5.16b,{v24.16b},v5.16b
 tbl v6.16b,{v24.16b},v6.16b
 zip1 v7.16b,v5.16b,v6.16b
 zip2 v16.16b,v5.16b,v6.16b

 // Integer group sum
 movi v17.4s,#0
 .long 0x4e8394f1 // sdot v17.4s,v7.16b,v3.16b
 .long 0x4e849611 // sdot v17.4s,v16.16b,v4.16b
 addv s17,v17.4s
 scvtf s17,s17

 // Add the group sum times both scales and 1/127 to the result
 fmov s30,w9
 fcvt s30,h30
 fmov s31,w10
 fcvt s31,h31
 fmul s30,s30,s31
 fmul s30,s30,s26
 fmadd s0,s17,s30,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q41NL weights and Q80 activations with SDOT, for CPUs with AArch64HasDotProduct
function AArch64DotProductQ41NLQ80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Value table, nibble mask and 1/127
 adrp x9,AArch64Q41NLValues@PAGE
 add x9,x9,AArch64Q41NLValues@PAGEOFF
 ld1 {v24.16b},[x9]
 movi v25.16b,#15
 movz w9,#0x0204
 movk w9,#0x3c01,lsl #16
 fmov s26,w9

.LLoop:

 // Load the nibbles, the activations and both scales
 ld1 {v1.16b},[x0],#16
 ldrh w9,[x0],#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Values of the weights 0..15 and 16..31, interleaved from the low (even) and the high (odd) nibbles
 and v5.16b,v1.16b,v25.16b
 ushr v6.16b,v1.16b,#4
 tbl v5.16b,{v24.16b},v5.16b
 tbl v6.16b,{v24.16b},v6.16b
 zip1 v7.16b,v5.16b,v6.16b
 zip2 v16.16b,v5.16b,v6.16b

 // Integer group sum
 movi v17.4s,#0
 .long 0x4e8394f1 // sdot v17.4s,v7.16b,v3.16b
 .long 0x4e849611 // sdot v17.4s,v16.16b,v4.16b
 addv s17,v17.4s
 scvtf s17,s17

 // Add the group sum times both scales and 1/127 to the result
 fmov s30,w9
 fcvt s30,h30
 fmov s31,w10
 fcvt s31,h31
 fmul s30,s30,s31
 fmul s30,s30,s26
 fmadd s0,s17,s30,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q42NL weights and Q80 activations with SDOT, decoded like in AArch64DotProductQ42NLQ80, for CPUs with
// AArch64HasDotProduct
function AArch64DotProductQ42NLQ80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Nibble mask, the nibble bias 8, 1/127, 1/7, 1/49 and 1.0
 movi v24.16b,#15
 movi v26.16b,#8
 movz w9,#0x0204
 movk w9,#0x3c01,lsl #16
 fmov s27,w9
 movz w9,#0x4925
 movk w9,#0x3e12,lsl #16
 fmov s28,w9
 movz w9,#0x2f05
 movk w9,#0x3ca7,lsl #16
 fmov s2,w9
 movz w9,#0x3f80,lsl #16
 fmov s29,w9

.LLoop:

 // Load the nibbles, the fp8 scale, the curve, the activations and their scale
 ld1 {v1.16b},[x0],#16
 ldrb w9,[x0]
 ldrsb w11,[x0,#1]
 add x0,x0,#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Signed values k of the weights 0..15 and 16..31, interleaved from the low and the high nibbles, and k*|k|
 and v5.16b,v1.16b,v24.16b
 ushr v6.16b,v1.16b,#4
 sub v5.16b,v5.16b,v26.16b
 sub v6.16b,v6.16b,v26.16b
 zip1 v7.16b,v5.16b,v6.16b
 zip2 v16.16b,v5.16b,v6.16b
 abs v18.16b,v7.16b
 mul v18.16b,v18.16b,v7.16b
 abs v19.16b,v16.16b
 mul v19.16b,v19.16b,v16.16b

 // sum(k*x) in s5 and sum(k*|k|*x) in s6
 movi v17.4s,#0
 movi v20.4s,#0
 .long 0x4e8394f1 // sdot v17.4s,v7.16b,v3.16b
 .long 0x4e849611 // sdot v17.4s,v16.16b,v4.16b
 .long 0x4e839654 // sdot v20.4s,v18.16b,v3.16b
 .long 0x4e849674 // sdot v20.4s,v19.16b,v4.16b
 addv s5,v17.4s
 scvtf s5,s5
 addv s6,v20.4s
 scvtf s6,s6

 // Both scales, the fp8 E5M2 scale is the upper byte of a fp16
 lsl w9,w9,#8
 fmov s7,w9
 fcvt s7,h7
 fmov s16,w10
 fcvt s16,h16
 fmul s7,s7,s16

 // Add ((1-c)*sum(k*x)/7)+(c*sum(k*|k|*x)/49) times both scales to the result
 scvtf s16,w11
 fmul s16,s16,s27
 fsub s17,s29,s16
 fmul s17,s17,s28
 fmul s16,s16,s2
 fmul s5,s5,s17
 fmadd s5,s6,s16,s5
 fmadd s0,s5,s7,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q43NL weights and Q80 activations with SDOT, decoded like in AArch64DotProductQ43NLQ80, for CPUs with
// AArch64HasDotProduct
function AArch64DotProductQ43NLQ80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Nibble mask, the nibble bias 8, 1/127, 1/7, 1/49 and 1.0
 movi v24.16b,#15
 movi v26.16b,#8
 movz w9,#0x0204
 movk w9,#0x3c01,lsl #16
 fmov s27,w9
 movz w9,#0x4925
 movk w9,#0x3e12,lsl #16
 fmov s28,w9
 movz w9,#0x2f05
 movk w9,#0x3ca7,lsl #16
 fmov s2,w9
 movz w9,#0x3f80,lsl #16
 fmov s29,w9

.LLoop:

 // Load the nibbles, the fp16 scale, the curve, the activations and their scale
 ld1 {v1.16b},[x0],#16
 ldrh w9,[x0]
 ldrsb w11,[x0,#2]
 add x0,x0,#3
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Signed values k of the weights 0..15 and 16..31, interleaved from the low and the high nibbles, and k*|k|
 and v5.16b,v1.16b,v24.16b
 ushr v6.16b,v1.16b,#4
 sub v5.16b,v5.16b,v26.16b
 sub v6.16b,v6.16b,v26.16b
 zip1 v7.16b,v5.16b,v6.16b
 zip2 v16.16b,v5.16b,v6.16b
 abs v18.16b,v7.16b
 mul v18.16b,v18.16b,v7.16b
 abs v19.16b,v16.16b
 mul v19.16b,v19.16b,v16.16b

 // sum(k*x) in s5 and sum(k*|k|*x) in s6
 movi v17.4s,#0
 movi v20.4s,#0
 .long 0x4e8394f1 // sdot v17.4s,v7.16b,v3.16b
 .long 0x4e849611 // sdot v17.4s,v16.16b,v4.16b
 .long 0x4e839654 // sdot v20.4s,v18.16b,v3.16b
 .long 0x4e849674 // sdot v20.4s,v19.16b,v4.16b
 addv s5,v17.4s
 scvtf s5,s5
 addv s6,v20.4s
 scvtf s6,s6

 // Both scales
 fmov s7,w9
 fcvt s7,h7
 fmov s16,w10
 fcvt s16,h16
 fmul s7,s7,s16

 // Add ((1-c)*sum(k*x)/7)+(c*sum(k*|k|*x)/49) times both scales to the result
 scvtf s16,w11
 fmul s16,s16,s27
 fsub s17,s29,s16
 fmul s17,s17,s28
 fmul s16,s16,s2
 fmul s5,s5,s17
 fmadd s5,s6,s16,s5
 fmadd s0,s5,s7,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Dot product of Q80 weights and Q80 activations with SDOT, for CPUs with AArch64HasDotProduct
function AArch64DotProductQ80Q80DotProd(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; nostackframe;
asm

 // Result in s0, count of groups in w2
 movi d0,#0
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

.LLoop:

 // Load the weights, the activations and both scales
 ld1 {v1.16b,v2.16b},[x0],#32
 ldrh w9,[x0],#2
 ld1 {v3.16b,v4.16b},[x1],#32
 ldrh w10,[x1],#2

 // Integer group sum
 movi v5.4s,#0
 .long 0x4e839425 // sdot v5.4s,v1.16b,v3.16b
 .long 0x4e849445 // sdot v5.4s,v2.16b,v4.16b
 addv s5,v5.4s
 scvtf s5,s5

 // Add the group sum times both scales to the result
 fmov s22,w9
 fcvt s22,h22
 fmov s23,w10
 fcvt s23,h23
 fmul s22,s22,s23
 fmadd s0,s5,s22,s0

 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// Quantizes floats into Q80 groups, with the same bytes as the Pascal path: the scale is max(|x|)/127, a group with a
// scale below 1e-6 becomes zero, a value becomes round half to even of the exact quotient x/scale, and the scale is
// stored as fp16 with a truncated mantissa. The single precision quotient can round onto a half; then the sign of
// the exact remainder x-(q*scale), computed with a fused multiply-subtract, moves it by a quarter before rounding.
procedure AArch64QuantizeQ80(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; nostackframe;
asm

 // Count of groups in w2
 cmp w2,#32
 b.lt .LExit
 lsr w2,w2,#5

 // Constants: 127.0, 1e-6 as double, 0.5, 0.25, zero and the sign bit
 movz w9,#0x42fe,lsl #16
 fmov s16,w9
 movz x9,#0xed8d
 movk x9,#0xa0b5,lsl #16
 movk x9,#0xc6f7,lsl #32
 movk x9,#0x3eb0,lsl #48
 fmov d17,x9
 movz w9,#0x3f00,lsl #16
 dup v18.4s,w9
 movz w9,#0x3e80,lsl #16
 dup v19.4s,w9
 movi v20.4s,#0
 movz w9,#0x8000,lsl #16
 dup v21.4s,w9

.LLoop:

 // Load 32 floats
 ld1 {v0.4s,v1.4s,v2.4s,v3.4s},[x0],#64
 ld1 {v4.4s,v5.4s,v6.4s,v7.4s},[x0],#64

 // Largest magnitude of the group, NaNs are skipped like by the comparisons of the Pascal path
 fabs v22.4s,v0.4s
 fabs v23.4s,v1.4s
 fmaxnm v22.4s,v22.4s,v23.4s
 fabs v23.4s,v2.4s
 fmaxnm v22.4s,v22.4s,v23.4s
 fabs v23.4s,v3.4s
 fmaxnm v22.4s,v22.4s,v23.4s
 fabs v23.4s,v4.4s
 fmaxnm v22.4s,v22.4s,v23.4s
 fabs v23.4s,v5.4s
 fmaxnm v22.4s,v22.4s,v23.4s
 fabs v23.4s,v6.4s
 fmaxnm v22.4s,v22.4s,v23.4s
 fabs v23.4s,v7.4s
 fmaxnm v22.4s,v22.4s,v23.4s
 fmaxnm v22.4s,v22.4s,v20.4s
 ext v23.16b,v22.16b,v22.16b,#8
 fmaxnm v22.4s,v22.4s,v23.4s
 ext v23.16b,v22.16b,v22.16b,#4
 fmaxnm v22.4s,v22.4s,v23.4s

 // Scale, compared in double precision like the Pascal path
 fdiv s22,s22,s16
 fcvt d23,s22
 fcmp d23,d17
 b.mi .LZero
 fmov w9,s22
 dup v22.4s,w9

 // Quantize the floats 0..3
 fdiv v23.4s,v0.4s,v22.4s
 mov v24.16b,v0.16b
 fmls v24.4s,v23.4s,v22.4s
 frintn v25.4s,v23.4s
 fsub v25.4s,v23.4s,v25.4s
 fabs v25.4s,v25.4s
 fcmeq v25.4s,v25.4s,v18.4s
 and v26.16b,v24.16b,v21.16b
 orr v26.16b,v26.16b,v19.16b
 fcmeq v27.4s,v24.4s,v20.4s
 bic v26.16b,v26.16b,v27.16b
 and v26.16b,v26.16b,v25.16b
 fadd v23.4s,v23.4s,v26.4s
 fcvtns v0.4s,v23.4s

 // Quantize the floats 4..7
 fdiv v23.4s,v1.4s,v22.4s
 mov v24.16b,v1.16b
 fmls v24.4s,v23.4s,v22.4s
 frintn v25.4s,v23.4s
 fsub v25.4s,v23.4s,v25.4s
 fabs v25.4s,v25.4s
 fcmeq v25.4s,v25.4s,v18.4s
 and v26.16b,v24.16b,v21.16b
 orr v26.16b,v26.16b,v19.16b
 fcmeq v27.4s,v24.4s,v20.4s
 bic v26.16b,v26.16b,v27.16b
 and v26.16b,v26.16b,v25.16b
 fadd v23.4s,v23.4s,v26.4s
 fcvtns v1.4s,v23.4s

 // Quantize the floats 8..11
 fdiv v23.4s,v2.4s,v22.4s
 mov v24.16b,v2.16b
 fmls v24.4s,v23.4s,v22.4s
 frintn v25.4s,v23.4s
 fsub v25.4s,v23.4s,v25.4s
 fabs v25.4s,v25.4s
 fcmeq v25.4s,v25.4s,v18.4s
 and v26.16b,v24.16b,v21.16b
 orr v26.16b,v26.16b,v19.16b
 fcmeq v27.4s,v24.4s,v20.4s
 bic v26.16b,v26.16b,v27.16b
 and v26.16b,v26.16b,v25.16b
 fadd v23.4s,v23.4s,v26.4s
 fcvtns v2.4s,v23.4s

 // Quantize the floats 12..15
 fdiv v23.4s,v3.4s,v22.4s
 mov v24.16b,v3.16b
 fmls v24.4s,v23.4s,v22.4s
 frintn v25.4s,v23.4s
 fsub v25.4s,v23.4s,v25.4s
 fabs v25.4s,v25.4s
 fcmeq v25.4s,v25.4s,v18.4s
 and v26.16b,v24.16b,v21.16b
 orr v26.16b,v26.16b,v19.16b
 fcmeq v27.4s,v24.4s,v20.4s
 bic v26.16b,v26.16b,v27.16b
 and v26.16b,v26.16b,v25.16b
 fadd v23.4s,v23.4s,v26.4s
 fcvtns v3.4s,v23.4s

 // Quantize the floats 16..19
 fdiv v23.4s,v4.4s,v22.4s
 mov v24.16b,v4.16b
 fmls v24.4s,v23.4s,v22.4s
 frintn v25.4s,v23.4s
 fsub v25.4s,v23.4s,v25.4s
 fabs v25.4s,v25.4s
 fcmeq v25.4s,v25.4s,v18.4s
 and v26.16b,v24.16b,v21.16b
 orr v26.16b,v26.16b,v19.16b
 fcmeq v27.4s,v24.4s,v20.4s
 bic v26.16b,v26.16b,v27.16b
 and v26.16b,v26.16b,v25.16b
 fadd v23.4s,v23.4s,v26.4s
 fcvtns v4.4s,v23.4s

 // Quantize the floats 20..23
 fdiv v23.4s,v5.4s,v22.4s
 mov v24.16b,v5.16b
 fmls v24.4s,v23.4s,v22.4s
 frintn v25.4s,v23.4s
 fsub v25.4s,v23.4s,v25.4s
 fabs v25.4s,v25.4s
 fcmeq v25.4s,v25.4s,v18.4s
 and v26.16b,v24.16b,v21.16b
 orr v26.16b,v26.16b,v19.16b
 fcmeq v27.4s,v24.4s,v20.4s
 bic v26.16b,v26.16b,v27.16b
 and v26.16b,v26.16b,v25.16b
 fadd v23.4s,v23.4s,v26.4s
 fcvtns v5.4s,v23.4s

 // Quantize the floats 24..27
 fdiv v23.4s,v6.4s,v22.4s
 mov v24.16b,v6.16b
 fmls v24.4s,v23.4s,v22.4s
 frintn v25.4s,v23.4s
 fsub v25.4s,v23.4s,v25.4s
 fabs v25.4s,v25.4s
 fcmeq v25.4s,v25.4s,v18.4s
 and v26.16b,v24.16b,v21.16b
 orr v26.16b,v26.16b,v19.16b
 fcmeq v27.4s,v24.4s,v20.4s
 bic v26.16b,v26.16b,v27.16b
 and v26.16b,v26.16b,v25.16b
 fadd v23.4s,v23.4s,v26.4s
 fcvtns v6.4s,v23.4s

 // Quantize the floats 28..31
 fdiv v23.4s,v7.4s,v22.4s
 mov v24.16b,v7.16b
 fmls v24.4s,v23.4s,v22.4s
 frintn v25.4s,v23.4s
 fsub v25.4s,v23.4s,v25.4s
 fabs v25.4s,v25.4s
 fcmeq v25.4s,v25.4s,v18.4s
 and v26.16b,v24.16b,v21.16b
 orr v26.16b,v26.16b,v19.16b
 fcmeq v27.4s,v24.4s,v20.4s
 bic v26.16b,v26.16b,v27.16b
 and v26.16b,v26.16b,v25.16b
 fadd v23.4s,v23.4s,v26.4s
 fcvtns v7.4s,v23.4s

 // Narrow to the low bytes and store them
 uzp1 v0.8h,v0.8h,v1.8h
 uzp1 v2.8h,v2.8h,v3.8h
 uzp1 v4.8h,v4.8h,v5.8h
 uzp1 v6.8h,v6.8h,v7.8h
 uzp1 v24.16b,v0.16b,v2.16b
 uzp1 v25.16b,v4.16b,v6.16b
 st1 {v24.16b,v25.16b},[x1],#32

 // Scale as fp16 with a truncated mantissa: normal, subnormal, zero below 2^-24 and infinity from 2^16 on
 lsr w10,w9,#23
 lsr w11,w9,#13
 sub w11,w11,#0x1c000
 and w12,w9,#0x7fffff
 orr w12,w12,#0x800000
 mov w13,#126
 sub w13,w13,w10
 lsr w12,w12,w13
 cmp w10,#113
 csel w11,w11,w12,hs
 cmp w10,#103
 csel w11,w11,wzr,hs
 mov w12,#0x7c00
 cmp w10,#143
 csel w11,w12,w11,hs
 strh w11,[x1],#2

 subs w2,w2,#1
 b.ne .LLoop
 b .LExit

 // A group with a scale below 1e-6 becomes zero, scale included
.LZero:
 stp xzr,xzr,[x1]
 stp xzr,xzr,[x1,#16]
 strh wzr,[x1,#32]
 add x1,x1,#34
 subs w2,w2,#1
 b.ne .LLoop

.LExit:
end;

// RMS normalization with weights: aO[i]:=aWeight[i]*(aX[i]/sqrt((sum(aX[i]^2)/aSize)+aNormEps))
procedure AArch64RMSNorm(const aO,aX,aWeight:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat); assembler; nostackframe;
asm

 cmp x3,#0
 b.le .LExit

 // Sum of squares, sixteen, four and then single values at a time
 movi v1.4s,#0
 movi v2.4s,#0
 movi v3.4s,#0
 movi v4.4s,#0
 mov x9,x1
 mov x10,x3
 cmp x10,#16
 b.lt .LSum4
.LSum16:
 ld1 {v16.4s,v17.4s,v18.4s,v19.4s},[x9],#64
 fmla v1.4s,v16.4s,v16.4s
 fmla v2.4s,v17.4s,v17.4s
 fmla v3.4s,v18.4s,v18.4s
 fmla v4.4s,v19.4s,v19.4s
 sub x10,x10,#16
 cmp x10,#16
 b.ge .LSum16
.LSum4:
 cmp x10,#4
 b.lt .LSumLanes
 ld1 {v16.4s},[x9],#16
 fmla v1.4s,v16.4s,v16.4s
 sub x10,x10,#4
 b .LSum4
.LSumLanes:
 fadd v1.4s,v1.4s,v2.4s
 fadd v3.4s,v3.4s,v4.4s
 fadd v1.4s,v1.4s,v3.4s
 ext v2.16b,v1.16b,v1.16b,#8
 fadd v1.4s,v1.4s,v2.4s
 ext v2.16b,v1.16b,v1.16b,#4
 fadd v1.4s,v1.4s,v2.4s
 cbz x10,.LScale
.LSum1:
 ldr s16,[x9],#4
 fmadd s1,s16,s16,s1
 subs x10,x10,#1
 b.ne .LSum1

 // Scale 1/sqrt((sum/size)+eps) in all lanes of v1
.LScale:
 scvtf s2,x3
 fdiv s1,s1,s2
 fadd s1,s1,s0
 fsqrt s1,s1
 movz w9,#0x3f80,lsl #16
 fmov s2,w9
 fdiv s1,s2,s1
 fmov w9,s1
 dup v1.4s,w9

 // Output weight*(scale*x), sixteen, four and then single values at a time
 mov x10,x3
 cmp x10,#16
 b.lt .LOut4
.LOut16:
 ld1 {v16.4s,v17.4s,v18.4s,v19.4s},[x1],#64
 ld1 {v20.4s,v21.4s,v22.4s,v23.4s},[x2],#64
 fmul v16.4s,v16.4s,v1.4s
 fmul v17.4s,v17.4s,v1.4s
 fmul v18.4s,v18.4s,v1.4s
 fmul v19.4s,v19.4s,v1.4s
 fmul v16.4s,v16.4s,v20.4s
 fmul v17.4s,v17.4s,v21.4s
 fmul v18.4s,v18.4s,v22.4s
 fmul v19.4s,v19.4s,v23.4s
 st1 {v16.4s,v17.4s,v18.4s,v19.4s},[x0],#64
 sub x10,x10,#16
 cmp x10,#16
 b.ge .LOut16
.LOut4:
 cmp x10,#4
 b.lt .LOut1Start
 ld1 {v16.4s},[x1],#16
 ld1 {v20.4s},[x2],#16
 fmul v16.4s,v16.4s,v1.4s
 fmul v16.4s,v16.4s,v20.4s
 st1 {v16.4s},[x0],#16
 sub x10,x10,#4
 b .LOut4
.LOut1Start:
 cbz x10,.LExit
.LOut1:
 ldr s16,[x1],#4
 ldr s20,[x2],#4
 fmul s16,s16,s1
 fmul s16,s16,s20
 str s16,[x0],#4
 subs x10,x10,#1
 b.ne .LOut1

.LExit:
end;

// RMS normalization without weights: aO[i]:=aX[i]/sqrt((sum(aX[i]^2)/aSize)+aNormEps)
procedure AArch64RMSNormNoWeights(const aO,aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat); assembler; nostackframe;
asm

 cmp x2,#0
 b.le .LExit

 // Sum of squares, sixteen, four and then single values at a time
 movi v1.4s,#0
 movi v2.4s,#0
 movi v3.4s,#0
 movi v4.4s,#0
 mov x9,x1
 mov x10,x2
 cmp x10,#16
 b.lt .LSum4
.LSum16:
 ld1 {v16.4s,v17.4s,v18.4s,v19.4s},[x9],#64
 fmla v1.4s,v16.4s,v16.4s
 fmla v2.4s,v17.4s,v17.4s
 fmla v3.4s,v18.4s,v18.4s
 fmla v4.4s,v19.4s,v19.4s
 sub x10,x10,#16
 cmp x10,#16
 b.ge .LSum16
.LSum4:
 cmp x10,#4
 b.lt .LSumLanes
 ld1 {v16.4s},[x9],#16
 fmla v1.4s,v16.4s,v16.4s
 sub x10,x10,#4
 b .LSum4
.LSumLanes:
 fadd v1.4s,v1.4s,v2.4s
 fadd v3.4s,v3.4s,v4.4s
 fadd v1.4s,v1.4s,v3.4s
 ext v2.16b,v1.16b,v1.16b,#8
 fadd v1.4s,v1.4s,v2.4s
 ext v2.16b,v1.16b,v1.16b,#4
 fadd v1.4s,v1.4s,v2.4s
 cbz x10,.LScale
.LSum1:
 ldr s16,[x9],#4
 fmadd s1,s16,s16,s1
 subs x10,x10,#1
 b.ne .LSum1

 // Scale 1/sqrt((sum/size)+eps) in all lanes of v1
.LScale:
 scvtf s2,x2
 fdiv s1,s1,s2
 fadd s1,s1,s0
 fsqrt s1,s1
 movz w9,#0x3f80,lsl #16
 fmov s2,w9
 fdiv s1,s2,s1
 fmov w9,s1
 dup v1.4s,w9

 // Output scale*x, sixteen, four and then single values at a time
 mov x10,x2
 cmp x10,#16
 b.lt .LOut4
.LOut16:
 ld1 {v16.4s,v17.4s,v18.4s,v19.4s},[x1],#64
 fmul v16.4s,v16.4s,v1.4s
 fmul v17.4s,v17.4s,v1.4s
 fmul v18.4s,v18.4s,v1.4s
 fmul v19.4s,v19.4s,v1.4s
 st1 {v16.4s,v17.4s,v18.4s,v19.4s},[x0],#64
 sub x10,x10,#16
 cmp x10,#16
 b.ge .LOut16
.LOut4:
 cmp x10,#4
 b.lt .LOut1Start
 ld1 {v16.4s},[x1],#16
 fmul v16.4s,v16.4s,v1.4s
 st1 {v16.4s},[x0],#16
 sub x10,x10,#4
 b .LOut4
.LOut1Start:
 cbz x10,.LExit
.LOut1:
 ldr s16,[x1],#4
 fmul s16,s16,s1
 str s16,[x0],#4
 subs x10,x10,#1
 b.ne .LOut1

.LExit:
end;

// aX[i]:=aX[i]+aY[i]
procedure AArch64AddFloats(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt); assembler; nostackframe;
asm

 // Sixteen values at a time
 cmp x2,#16
 b.lt .LAdd4
.LAdd16:
 ld1 {v16.4s,v17.4s,v18.4s,v19.4s},[x0]
 ld1 {v20.4s,v21.4s,v22.4s,v23.4s},[x1],#64
 fadd v16.4s,v16.4s,v20.4s
 fadd v17.4s,v17.4s,v21.4s
 fadd v18.4s,v18.4s,v22.4s
 fadd v19.4s,v19.4s,v23.4s
 st1 {v16.4s,v17.4s,v18.4s,v19.4s},[x0],#64
 sub x2,x2,#16
 cmp x2,#16
 b.ge .LAdd16

 // Four values at a time
.LAdd4:
 cmp x2,#4
 b.lt .LAdd1Start
 ld1 {v16.4s},[x0]
 ld1 {v20.4s},[x1],#16
 fadd v16.4s,v16.4s,v20.4s
 st1 {v16.4s},[x0],#16
 sub x2,x2,#4
 b .LAdd4

 // Single values
.LAdd1Start:
 cmp x2,#0
 b.le .LExit
.LAdd1:
 ldr s16,[x0]
 ldr s20,[x1],#4
 fadd s16,s16,s20
 str s16,[x0],#4
 subs x2,x2,#1
 b.ne .LAdd1

.LExit:
end;

// aX[i]:=aX[i]+(aY[i]*aScale)
procedure AArch64AddFloatsWithFactor(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat); assembler; nostackframe;
asm

 // Scale in all lanes of v1
 fmov w9,s0
 dup v1.4s,w9

 // Sixteen values at a time
 cmp x2,#16
 b.lt .LAdd4
.LAdd16:
 ld1 {v16.4s,v17.4s,v18.4s,v19.4s},[x0]
 ld1 {v20.4s,v21.4s,v22.4s,v23.4s},[x1],#64
 fmla v16.4s,v20.4s,v1.4s
 fmla v17.4s,v21.4s,v1.4s
 fmla v18.4s,v22.4s,v1.4s
 fmla v19.4s,v23.4s,v1.4s
 st1 {v16.4s,v17.4s,v18.4s,v19.4s},[x0],#64
 sub x2,x2,#16
 cmp x2,#16
 b.ge .LAdd16

 // Four values at a time
.LAdd4:
 cmp x2,#4
 b.lt .LAdd1Start
 ld1 {v16.4s},[x0]
 ld1 {v20.4s},[x1],#16
 fmla v16.4s,v20.4s,v1.4s
 st1 {v16.4s},[x0],#16
 sub x2,x2,#4
 b .LAdd4

 // Single values
.LAdd1Start:
 cmp x2,#0
 b.le .LExit
.LAdd1:
 ldr s16,[x0]
 ldr s20,[x1],#4
 fmadd s16,s20,s0,s16
 str s16,[x0],#4
 subs x2,x2,#1
 b.ne .LAdd1

.LExit:
end;

// Softmax in place: aX[i]:=exp(aX[i]-max)/sum(exp(aX[j]-max)). The exp is vectorized in v16, with v17, v18, v19 and
// v5 as temporaries and its constants in v20..v31.
procedure AArch64SoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMInt32); assembler; nostackframe;
asm

 cmp w1,#0
 b.le .LExit
 sxtw x1,w1

 // Maximum, four and then single values at a time
 ld1r {v0.4s},[x0]
 mov x9,x0
 mov x10,x1
.LMax4:
 cmp x10,#4
 b.lt .LMaxLanes
 ld1 {v16.4s},[x9],#16
 fmax v0.4s,v0.4s,v16.4s
 sub x10,x10,#4
 b .LMax4
.LMaxLanes:
 ext v16.16b,v0.16b,v0.16b,#8
 fmax v0.4s,v0.4s,v16.4s
 ext v16.16b,v0.16b,v0.16b,#4
 fmax v0.4s,v0.4s,v16.4s
 cbz x10,.LMaxDone
.LMax1:
 ldr s16,[x9],#4
 fmax s0,s0,s16
 subs x10,x10,#1
 b.ne .LMax1
.LMaxDone:
 fmov w9,s0
 dup v1.4s,w9

 // Constants of the exp
 adrp x9,AArch64ExpConstants@PAGE
 add x9,x9,AArch64ExpConstants@PAGEOFF
 ld1r {v20.4s},[x9],#4
 ld1r {v21.4s},[x9],#4
 ld1r {v22.4s},[x9],#4
 ld1r {v23.4s},[x9],#4
 ld1r {v24.4s},[x9],#4
 ld1r {v25.4s},[x9],#4
 ld1r {v26.4s},[x9],#4
 ld1r {v27.4s},[x9],#4
 ld1r {v28.4s},[x9],#4
 ld1r {v29.4s},[x9],#4
 ld1r {v30.4s},[x9],#4
 ld1r {v31.4s},[x9]

 // exp(x-max) and its sum, four values at a time
 movi v2.4s,#0
 mov x9,x0
 mov x10,x1
.LExp4:
 cmp x10,#4
 b.lt .LExpLanes
 ld1 {v16.4s},[x9]
 fsub v16.4s,v16.4s,v1.4s
 fcmgt v5.4s,v21.4s,v16.4s
 fmin v16.4s,v16.4s,v20.4s
 fmax v16.4s,v16.4s,v21.4s
 fmul v17.4s,v16.4s,v22.4s
 frintn v17.4s,v17.4s
 fmls v16.4s,v17.4s,v23.4s
 fmls v16.4s,v17.4s,v24.4s
 mov v18.16b,v26.16b
 fmla v18.4s,v25.4s,v16.4s
 mov v19.16b,v27.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v28.16b
 fmla v18.4s,v19.4s,v16.4s
 mov v19.16b,v29.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v30.16b
 fmla v18.4s,v19.4s,v16.4s
 fmul v19.4s,v16.4s,v16.4s
 fmla v16.4s,v18.4s,v19.4s
 fadd v16.4s,v16.4s,v31.4s
 fcvtzs v17.4s,v17.4s
 shl v17.4s,v17.4s,#23
 add v17.4s,v17.4s,v31.4s
 fmul v16.4s,v16.4s,v17.4s
 bic v16.16b,v16.16b,v5.16b
 fadd v2.4s,v2.4s,v16.4s
 st1 {v16.4s},[x9],#16
 sub x10,x10,#4
 b .LExp4
.LExpLanes:
 ext v3.16b,v2.16b,v2.16b,#8
 fadd v2.4s,v2.4s,v3.4s
 ext v3.16b,v2.16b,v2.16b,#4
 fadd v2.4s,v2.4s,v3.4s
 cbz x10,.LNormalize

 // exp(x-max) and its sum, single values in lane 0
.LExp1:
 ldr s16,[x9]
 fsub v16.4s,v16.4s,v1.4s
 fcmgt v5.4s,v21.4s,v16.4s
 fmin v16.4s,v16.4s,v20.4s
 fmax v16.4s,v16.4s,v21.4s
 fmul v17.4s,v16.4s,v22.4s
 frintn v17.4s,v17.4s
 fmls v16.4s,v17.4s,v23.4s
 fmls v16.4s,v17.4s,v24.4s
 mov v18.16b,v26.16b
 fmla v18.4s,v25.4s,v16.4s
 mov v19.16b,v27.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v28.16b
 fmla v18.4s,v19.4s,v16.4s
 mov v19.16b,v29.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v30.16b
 fmla v18.4s,v19.4s,v16.4s
 fmul v19.4s,v16.4s,v16.4s
 fmla v16.4s,v18.4s,v19.4s
 fadd v16.4s,v16.4s,v31.4s
 fcvtzs v17.4s,v17.4s
 shl v17.4s,v17.4s,#23
 add v17.4s,v17.4s,v31.4s
 fmul v16.4s,v16.4s,v17.4s
 bic v16.16b,v16.16b,v5.16b
 fadd s2,s2,s16
 str s16,[x9],#4
 subs x10,x10,#1
 b.ne .LExp1

 // Multiply by 1/sum, four and then single values at a time
.LNormalize:
 movz w9,#0x3f80,lsl #16
 fmov s3,w9
 fdiv s3,s3,s2
 fmov w9,s3
 dup v3.4s,w9
 mov x9,x0
 mov x10,x1
.LNormalize4:
 cmp x10,#4
 b.lt .LNormalize1Start
 ld1 {v16.4s},[x9]
 fmul v16.4s,v16.4s,v3.4s
 st1 {v16.4s},[x9],#16
 sub x10,x10,#4
 b .LNormalize4
.LNormalize1Start:
 cbz x10,.LExit
.LNormalize1:
 ldr s16,[x9]
 fmul s16,s16,s3
 str s16,[x9],#4
 subs x10,x10,#1
 b.ne .LNormalize1

.LExit:
end;

// SwiGLU: aOut[i]:=(aA[i]/(1+exp(-aA[i])))*aB[i], the exp vectorized like in AArch64SoftMax
procedure AArch64DoSwiGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32); assembler; nostackframe;
asm

 cmp w3,#0
 b.le .LExit
 sxtw x3,w3

 // Constants of the exp
 adrp x9,AArch64ExpConstants@PAGE
 add x9,x9,AArch64ExpConstants@PAGEOFF
 ld1r {v20.4s},[x9],#4
 ld1r {v21.4s},[x9],#4
 ld1r {v22.4s},[x9],#4
 ld1r {v23.4s},[x9],#4
 ld1r {v24.4s},[x9],#4
 ld1r {v25.4s},[x9],#4
 ld1r {v26.4s},[x9],#4
 ld1r {v27.4s},[x9],#4
 ld1r {v28.4s},[x9],#4
 ld1r {v29.4s},[x9],#4
 ld1r {v30.4s},[x9],#4
 ld1r {v31.4s},[x9]

 // Four values at a time
.L4:
 cmp x3,#4
 b.lt .L1Start
 ld1 {v0.4s},[x1],#16
 ld1 {v1.4s},[x2],#16
 fneg v16.4s,v0.4s
 fcmgt v5.4s,v21.4s,v16.4s
 fmin v16.4s,v16.4s,v20.4s
 fmax v16.4s,v16.4s,v21.4s
 fmul v17.4s,v16.4s,v22.4s
 frintn v17.4s,v17.4s
 fmls v16.4s,v17.4s,v23.4s
 fmls v16.4s,v17.4s,v24.4s
 mov v18.16b,v26.16b
 fmla v18.4s,v25.4s,v16.4s
 mov v19.16b,v27.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v28.16b
 fmla v18.4s,v19.4s,v16.4s
 mov v19.16b,v29.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v30.16b
 fmla v18.4s,v19.4s,v16.4s
 fmul v19.4s,v16.4s,v16.4s
 fmla v16.4s,v18.4s,v19.4s
 fadd v16.4s,v16.4s,v31.4s
 fcvtzs v17.4s,v17.4s
 shl v17.4s,v17.4s,#23
 add v17.4s,v17.4s,v31.4s
 fmul v16.4s,v16.4s,v17.4s
 bic v16.16b,v16.16b,v5.16b
 fadd v16.4s,v16.4s,v31.4s
 fdiv v16.4s,v0.4s,v16.4s
 fmul v16.4s,v16.4s,v1.4s
 st1 {v16.4s},[x0],#16
 sub x3,x3,#4
 b .L4

 // Single values in lane 0
.L1Start:
 cbz x3,.LExit
.L1:
 ldr s0,[x1],#4
 ldr s1,[x2],#4
 fneg v16.4s,v0.4s
 fcmgt v5.4s,v21.4s,v16.4s
 fmin v16.4s,v16.4s,v20.4s
 fmax v16.4s,v16.4s,v21.4s
 fmul v17.4s,v16.4s,v22.4s
 frintn v17.4s,v17.4s
 fmls v16.4s,v17.4s,v23.4s
 fmls v16.4s,v17.4s,v24.4s
 mov v18.16b,v26.16b
 fmla v18.4s,v25.4s,v16.4s
 mov v19.16b,v27.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v28.16b
 fmla v18.4s,v19.4s,v16.4s
 mov v19.16b,v29.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v30.16b
 fmla v18.4s,v19.4s,v16.4s
 fmul v19.4s,v16.4s,v16.4s
 fmla v16.4s,v18.4s,v19.4s
 fadd v16.4s,v16.4s,v31.4s
 fcvtzs v17.4s,v17.4s
 shl v17.4s,v17.4s,#23
 add v17.4s,v17.4s,v31.4s
 fmul v16.4s,v16.4s,v17.4s
 bic v16.16b,v16.16b,v5.16b
 fadd s16,s16,s31
 fdiv s16,s0,s16
 fmul s16,s16,s1
 str s16,[x0],#4
 subs x3,x3,#1
 b.ne .L1

.LExit:
end;

// GEGLU with the tanh approximation of GELU: 0.5*x*(1+tanh(y)) with y=0.797885*(x+(0.044715*x^3)) equals
// x/(1+exp(-2*y)), so aOut[i]:=(x/(1+exp(-2*y)))*aB[i], the exp vectorized like in AArch64SoftMax
procedure AArch64DoGEGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32); assembler; nostackframe;
asm

 cmp w3,#0
 b.le .LExit
 sxtw x3,w3

 // Constants of the exp, 0.044715 and -2*0.797885
 adrp x9,AArch64ExpConstants@PAGE
 add x9,x9,AArch64ExpConstants@PAGEOFF
 ld1r {v20.4s},[x9],#4
 ld1r {v21.4s},[x9],#4
 ld1r {v22.4s},[x9],#4
 ld1r {v23.4s},[x9],#4
 ld1r {v24.4s},[x9],#4
 ld1r {v25.4s},[x9],#4
 ld1r {v26.4s},[x9],#4
 ld1r {v27.4s},[x9],#4
 ld1r {v28.4s},[x9],#4
 ld1r {v29.4s},[x9],#4
 ld1r {v30.4s},[x9],#4
 ld1r {v31.4s},[x9]
 movz w9,#0x2713
 movk w9,#0x3d37,lsl #16
 dup v2.4s,w9
 movz w9,#0x4231
 movk w9,#0xbfcc,lsl #16
 dup v3.4s,w9

 // Four values at a time
.L4:
 cmp x3,#4
 b.lt .L1Start
 ld1 {v0.4s},[x1],#16
 ld1 {v1.4s},[x2],#16
 fmul v6.4s,v0.4s,v0.4s
 fmul v6.4s,v6.4s,v0.4s
 mov v7.16b,v0.16b
 fmla v7.4s,v6.4s,v2.4s
 fmul v16.4s,v7.4s,v3.4s
 fcmgt v5.4s,v21.4s,v16.4s
 fmin v16.4s,v16.4s,v20.4s
 fmax v16.4s,v16.4s,v21.4s
 fmul v17.4s,v16.4s,v22.4s
 frintn v17.4s,v17.4s
 fmls v16.4s,v17.4s,v23.4s
 fmls v16.4s,v17.4s,v24.4s
 mov v18.16b,v26.16b
 fmla v18.4s,v25.4s,v16.4s
 mov v19.16b,v27.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v28.16b
 fmla v18.4s,v19.4s,v16.4s
 mov v19.16b,v29.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v30.16b
 fmla v18.4s,v19.4s,v16.4s
 fmul v19.4s,v16.4s,v16.4s
 fmla v16.4s,v18.4s,v19.4s
 fadd v16.4s,v16.4s,v31.4s
 fcvtzs v17.4s,v17.4s
 shl v17.4s,v17.4s,#23
 add v17.4s,v17.4s,v31.4s
 fmul v16.4s,v16.4s,v17.4s
 bic v16.16b,v16.16b,v5.16b
 fadd v16.4s,v16.4s,v31.4s
 fdiv v16.4s,v0.4s,v16.4s
 fmul v16.4s,v16.4s,v1.4s
 st1 {v16.4s},[x0],#16
 sub x3,x3,#4
 b .L4

 // Single values in lane 0
.L1Start:
 cbz x3,.LExit
.L1:
 ldr s0,[x1],#4
 ldr s1,[x2],#4
 fmul v6.4s,v0.4s,v0.4s
 fmul v6.4s,v6.4s,v0.4s
 mov v7.16b,v0.16b
 fmla v7.4s,v6.4s,v2.4s
 fmul v16.4s,v7.4s,v3.4s
 fcmgt v5.4s,v21.4s,v16.4s
 fmin v16.4s,v16.4s,v20.4s
 fmax v16.4s,v16.4s,v21.4s
 fmul v17.4s,v16.4s,v22.4s
 frintn v17.4s,v17.4s
 fmls v16.4s,v17.4s,v23.4s
 fmls v16.4s,v17.4s,v24.4s
 mov v18.16b,v26.16b
 fmla v18.4s,v25.4s,v16.4s
 mov v19.16b,v27.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v28.16b
 fmla v18.4s,v19.4s,v16.4s
 mov v19.16b,v29.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v30.16b
 fmla v18.4s,v19.4s,v16.4s
 fmul v19.4s,v16.4s,v16.4s
 fmla v16.4s,v18.4s,v19.4s
 fadd v16.4s,v16.4s,v31.4s
 fcvtzs v17.4s,v17.4s
 shl v17.4s,v17.4s,#23
 add v17.4s,v17.4s,v31.4s
 fmul v16.4s,v16.4s,v17.4s
 bic v16.16b,v16.16b,v5.16b
 fadd s16,s16,s31
 fdiv s16,s0,s16
 fmul s16,s16,s1
 str s16,[x0],#4
 subs x3,x3,#1
 b.ne .L1

.LExit:
end;

// RoPE of one head with interleaved pairs: (v0,v1):=((v0*cos)-(v1*sin),(v0*sin)+(v1*cos)), the cache holds sin and cos
// per pair. Like the Pascal path it rotates every pair of the head, the cache is the identity beyond aRotaryDim.
procedure AArch64CachedRoPESingleHeadInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32); assembler; nostackframe;
asm

 // Count of pairs in w9
 cmp w2,#0
 b.le .LExit
 add w9,w2,#1
 lsr w9,w9,#1

 // Four pairs at a time, de-interleaved into even and odd values and into sines and cosines
.L4:
 cmp w9,#4
 b.lt .L1Start
 ld2 {v0.4s,v1.4s},[x0]
 ld2 {v2.4s,v3.4s},[x1],#32
 fmul v4.4s,v0.4s,v3.4s
 fmls v4.4s,v1.4s,v2.4s
 fmul v5.4s,v0.4s,v2.4s
 fmla v5.4s,v1.4s,v3.4s
 st2 {v4.4s,v5.4s},[x0],#32
 sub w9,w9,#4
 b .L4

 // Single pairs
.L1Start:
 cbz w9,.LExit
.L1:
 ldp s0,s1,[x0]
 ldp s2,s3,[x1],#8
 fmul s4,s0,s3
 fmsub s4,s1,s2,s4
 fmul s5,s0,s2
 fmadd s5,s1,s3,s5
 stp s4,s5,[x0],#8
 subs w9,w9,#1
 b.ne .L1

.LExit:
end;

// RoPE of one head with the pairs (i,i+aHeadDim/2), the cache holds sin and cos of pair i at 2i and 2i+1
procedure AArch64CachedRoPESingleHeadNonInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32); assembler; nostackframe;
asm

 // Count of pairs in w9, second half in x10
 cmp w2,#2
 b.lt .LExit
 lsr w9,w2,#1
 add x10,x0,w9,uxtw #2

 // Four pairs at a time
.L4:
 cmp w9,#4
 b.lt .L1Start
 ld1 {v0.4s},[x0]
 ld1 {v1.4s},[x10]
 ld2 {v2.4s,v3.4s},[x1],#32
 fmul v4.4s,v0.4s,v3.4s
 fmls v4.4s,v1.4s,v2.4s
 fmul v5.4s,v0.4s,v2.4s
 fmla v5.4s,v1.4s,v3.4s
 st1 {v4.4s},[x0],#16
 st1 {v5.4s},[x10],#16
 sub w9,w9,#4
 b .L4

 // Single pairs
.L1Start:
 cbz w9,.LExit
.L1:
 ldr s0,[x0]
 ldr s1,[x10]
 ldp s2,s3,[x1],#8
 fmul s4,s0,s3
 fmsub s4,s1,s2,s4
 fmul s5,s0,s2
 fmadd s5,s1,s3,s5
 str s4,[x0],#4
 str s5,[x10],#4
 subs w9,w9,#1
 b.ne .L1

.LExit:
end;

// Attention of one head without softcapping: scores q.k/sqrt(aHeadDim) into aAttH, softmax over them (aAttH holds the
// weights afterwards) and the weighted sum of the value rows into aXOut. Key and value rows are aKVDim floats apart.
procedure AArch64Attention(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32); assembler; nostackframe;
asm

 cmp w5,#0
 b.le .LExit
 sxtw x5,w5
 sxtw x6,w6
 lsl x6,x6,#2
 cmp w7,#0
 b.gt .LScores

 // Without keys the output is zero
.LZero:
 str wzr,[x0],#4
 subs x5,x5,#1
 b.ne .LZero
 b .LExit

 // Scores and their maximum in s2
.LScores:
 sxtw x7,w7
 scvtf s1,x5
 fsqrt s1,s1
 movz w9,#0xff80,lsl #16
 fmov s2,w9
 mov x9,x3
 mov x10,x1
 mov x11,x7
.LScoreLoop:
 mov x12,x2
 mov x13,x9
 mov x14,x5
 movi v16.4s,#0
 movi v17.4s,#0
.LDot8:
 cmp x14,#8
 b.lt .LDot4
 ld1 {v18.4s,v19.4s},[x12],#32
 ld1 {v20.4s,v21.4s},[x13],#32
 fmla v16.4s,v18.4s,v20.4s
 fmla v17.4s,v19.4s,v21.4s
 sub x14,x14,#8
 b .LDot8
.LDot4:
 cmp x14,#4
 b.lt .LDotLanes
 ld1 {v18.4s},[x12],#16
 ld1 {v20.4s},[x13],#16
 fmla v16.4s,v18.4s,v20.4s
 sub x14,x14,#4
.LDotLanes:
 fadd v16.4s,v16.4s,v17.4s
 ext v17.16b,v16.16b,v16.16b,#8
 fadd v16.4s,v16.4s,v17.4s
 ext v17.16b,v16.16b,v16.16b,#4
 fadd v16.4s,v16.4s,v17.4s
 cbz x14,.LDotDone
.LDot1:
 ldr s18,[x12],#4
 ldr s20,[x13],#4
 fmadd s16,s18,s20,s16
 subs x14,x14,#1
 b.ne .LDot1
.LDotDone:
 fdiv s16,s16,s1
 fmax s2,s2,s16
 str s16,[x10],#4
 add x9,x9,x6
 subs x11,x11,#1
 b.ne .LScoreLoop
 fmov w9,s2
 dup v1.4s,w9

 // Constants of the exp
 adrp x9,AArch64ExpConstants@PAGE
 add x9,x9,AArch64ExpConstants@PAGEOFF
 ld1r {v20.4s},[x9],#4
 ld1r {v21.4s},[x9],#4
 ld1r {v22.4s},[x9],#4
 ld1r {v23.4s},[x9],#4
 ld1r {v24.4s},[x9],#4
 ld1r {v25.4s},[x9],#4
 ld1r {v26.4s},[x9],#4
 ld1r {v27.4s},[x9],#4
 ld1r {v28.4s},[x9],#4
 ld1r {v29.4s},[x9],#4
 ld1r {v30.4s},[x9],#4
 ld1r {v31.4s},[x9]

 // exp(score-max) and its sum, four values at a time
 movi v2.4s,#0
 mov x9,x1
 mov x10,x7
.LExp4:
 cmp x10,#4
 b.lt .LExpLanes
 ld1 {v16.4s},[x9]
 fsub v16.4s,v16.4s,v1.4s
 fcmgt v5.4s,v21.4s,v16.4s
 fmin v16.4s,v16.4s,v20.4s
 fmax v16.4s,v16.4s,v21.4s
 fmul v17.4s,v16.4s,v22.4s
 frintn v17.4s,v17.4s
 fmls v16.4s,v17.4s,v23.4s
 fmls v16.4s,v17.4s,v24.4s
 mov v18.16b,v26.16b
 fmla v18.4s,v25.4s,v16.4s
 mov v19.16b,v27.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v28.16b
 fmla v18.4s,v19.4s,v16.4s
 mov v19.16b,v29.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v30.16b
 fmla v18.4s,v19.4s,v16.4s
 fmul v19.4s,v16.4s,v16.4s
 fmla v16.4s,v18.4s,v19.4s
 fadd v16.4s,v16.4s,v31.4s
 fcvtzs v17.4s,v17.4s
 shl v17.4s,v17.4s,#23
 add v17.4s,v17.4s,v31.4s
 fmul v16.4s,v16.4s,v17.4s
 bic v16.16b,v16.16b,v5.16b
 fadd v2.4s,v2.4s,v16.4s
 st1 {v16.4s},[x9],#16
 sub x10,x10,#4
 b .LExp4
.LExpLanes:
 ext v3.16b,v2.16b,v2.16b,#8
 fadd v2.4s,v2.4s,v3.4s
 ext v3.16b,v2.16b,v2.16b,#4
 fadd v2.4s,v2.4s,v3.4s
 cbz x10,.LNormalize

 // exp(score-max) and its sum, single values in lane 0
.LExp1:
 ldr s16,[x9]
 fsub v16.4s,v16.4s,v1.4s
 fcmgt v5.4s,v21.4s,v16.4s
 fmin v16.4s,v16.4s,v20.4s
 fmax v16.4s,v16.4s,v21.4s
 fmul v17.4s,v16.4s,v22.4s
 frintn v17.4s,v17.4s
 fmls v16.4s,v17.4s,v23.4s
 fmls v16.4s,v17.4s,v24.4s
 mov v18.16b,v26.16b
 fmla v18.4s,v25.4s,v16.4s
 mov v19.16b,v27.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v28.16b
 fmla v18.4s,v19.4s,v16.4s
 mov v19.16b,v29.16b
 fmla v19.4s,v18.4s,v16.4s
 mov v18.16b,v30.16b
 fmla v18.4s,v19.4s,v16.4s
 fmul v19.4s,v16.4s,v16.4s
 fmla v16.4s,v18.4s,v19.4s
 fadd v16.4s,v16.4s,v31.4s
 fcvtzs v17.4s,v17.4s
 shl v17.4s,v17.4s,#23
 add v17.4s,v17.4s,v31.4s
 fmul v16.4s,v16.4s,v17.4s
 bic v16.16b,v16.16b,v5.16b
 fadd s2,s2,s16
 str s16,[x9],#4
 subs x10,x10,#1
 b.ne .LExp1

 // Weights exp(score-max)/sum, divided like in the Pascal path
.LNormalize:
 fmov w9,s2
 dup v2.4s,w9
 mov x9,x1
 mov x10,x7
.LNormalize4:
 cmp x10,#4
 b.lt .LNormalize1Start
 ld1 {v16.4s},[x9]
 fdiv v16.4s,v16.4s,v2.4s
 st1 {v16.4s},[x9],#16
 sub x10,x10,#4
 b .LNormalize4
.LNormalize1Start:
 cbz x10,.LMix16
.LNormalize1:
 ldr s16,[x9]
 fdiv s16,s16,s2
 str s16,[x9],#4
 subs x10,x10,#1
 b.ne .LNormalize1

 // Weighted sum of the value rows, sixteen columns at a time, x9 points to the current value column
.LMix16:
 mov x9,x4
 mov x15,x5
.LMix16Loop:
 cmp x15,#16
 b.lt .LMix4
 movi v16.4s,#0
 movi v17.4s,#0
 movi v18.4s,#0
 movi v19.4s,#0
 mov x12,x9
 mov x13,x1
 mov x11,x7
.LMix16Row:
 ld1r {v20.4s},[x13],#4
 ld1 {v24.4s,v25.4s,v26.4s,v27.4s},[x12]
 add x12,x12,x6
 fmla v16.4s,v24.4s,v20.4s
 fmla v17.4s,v25.4s,v20.4s
 fmla v18.4s,v26.4s,v20.4s
 fmla v19.4s,v27.4s,v20.4s
 subs x11,x11,#1
 b.ne .LMix16Row
 st1 {v16.4s,v17.4s,v18.4s,v19.4s},[x0],#64
 add x9,x9,#64
 sub x15,x15,#16
 b .LMix16Loop

 // Four columns at a time
.LMix4:
 cmp x15,#4
 b.lt .LMix1
 movi v16.4s,#0
 mov x12,x9
 mov x13,x1
 mov x11,x7
.LMix4Row:
 ld1r {v20.4s},[x13],#4
 ld1 {v24.4s},[x12]
 add x12,x12,x6
 fmla v16.4s,v24.4s,v20.4s
 subs x11,x11,#1
 b.ne .LMix4Row
 st1 {v16.4s},[x0],#16
 add x9,x9,#16
 sub x15,x15,#4
 b .LMix4

 // Single columns
.LMix1:
 cbz x15,.LExit
 movi d16,#0
 mov x12,x9
 mov x13,x1
 mov x11,x7
.LMix1Row:
 ldr s20,[x13],#4
 ldr s24,[x12]
 add x12,x12,x6
 fmadd s16,s20,s24,s16
 subs x11,x11,#1
 b.ne .LMix1Row
 str s16,[x0],#4
 add x9,x9,#4
 sub x15,x15,#1
 b .LMix1

.LExit:
end;
{$endif}

end.
