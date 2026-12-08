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
unit PasLLM.Backend.CPU.X86;
{$i PasLLM.inc}

interface

uses PasLLM.Types,
     PasLLM.Tensor;

{$ifdef cpuamd64}
function AMD64DotProductQ3F8Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductQ3F8F8E5M2(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductQ40Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductQ40NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductQ41NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductQ42NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductQ43NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductQ80Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductF8E5M2Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductF8E5M2F8E5M2(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductBF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
function AMD64DotProductF32Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64RMSNorm(const aO,aX,aWeight:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;aNormEps:TPasLLMFloat); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64RMSNormNoWeights(const aO,aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;aNormEps:TPasLLMFloat); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64ClipFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aMin,aMax:TPasLLMFloat); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64AddFloats(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64AddFloatsWithFactor(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat); {$ifdef fpc}ms_abi_default;{$endif}
function AMD64Exp(f:TPasLLMFloat):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64SoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
// Needs AVX2. Divides every value by aDivisor in place, each quotient rounded as on its own, and returns the largest
// quotient; NaN values other than the first are passed over, as by a scan that keeps the first of equal values
function AMD64DivideMaximum(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aDivisor:TPasLLMFloat):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
// Needs AVX2. The single precision sum of the values in their order, one addition after another
function AMD64SequentialSum(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
// Needs AVX2. Multiplies every value by aScale in place
procedure AMD64ScaleFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64MatMulQ3F8Q80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64MatMulQ3F8F8E5M2(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64MatMulQ40Q80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64MatMulQ40NLQ80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64MatMulQ41NLQ80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64MatMulQ42NLQ80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64MatMulQ43NLQ80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64MatMulQ80Q80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64MatMulF8E5M2F8E5M2(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64CachedRoPESingleHeadInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64CachedRoPESingleHeadNonInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64Attention(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64DoGEGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
procedure AMD64DoSwiGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32); {$ifdef fpc}ms_abi_default;{$endif}
{$endif}

implementation

{$ifdef cpuamd64}
function AMD64DotProductQ3F8Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
     TAlign4xUInt32=record
      Values:array[0..3] of TPasLLMUInt32;
     end {$ifndef fpc}align 16{$endif};
     TAlign8xUInt32=record
      Values:array[0..7] of TPasLLMUInt32;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_4:TAlign16xUInt8=(Values:(128,0,128,4,128,8,128,12,0,0,0,0,0,0,0,0));
      LCPI0_1:TAlign8xUInt32=(Values:(8,11,14,17,20,23,26,29));
      LCPI0_2:TAlign8xUInt32=(Values:($3f800000,$3f400000,$3f000000,$3e800000,$80000000,$be800000,$bf000000,$bf400000));
      LCPI0_3:TPasLLMUInt32=TPasLLMUInt32($3f800000);
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  sub rsp, 104
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  test r8d, r8d
  jle @LBB0_1
  mov eax, r8d
  vpxor xmm0, xmm0, xmm0
  xor r8d, r8d
  vmovq xmm1, qword ptr [rip + LCPI0_4]
  vmovdqu ymm2, yword ptr [rip + LCPI0_1]
  vmovdqu ymm3, yword ptr [rip + LCPI0_2]
  vxorps xmm4, xmm4, xmm4
@LBB0_5:
  vpmovsxbd ymm6, qword ptr [rdx]
  vpmovsxbd ymm7, qword ptr [rdx + 8]
  vpmovsxbd ymm8, qword ptr [rdx + 16]
  vpmovsxbd ymm9, qword ptr [rdx + 24]
  vpinsrw xmm5, xmm0, word ptr [rdx + 32], 0
  vcvtph2ps xmm5, xmm5
  vbroadcastss ymm5, xmm5
  vcvtdq2ps ymm6, ymm6
  vcvtdq2ps ymm7, ymm7
  vcvtdq2ps ymm8, ymm8
  vmovdqu xmm10, dqword ptr [rcx]
  vpshufb xmm10, xmm10, xmm1
  vcvtph2ps xmm10, xmm10
  vpbroadcastd ymm11, dword ptr [rcx]
  vcvtdq2ps ymm9, ymm9
  vpsrlvd ymm11, ymm11, ymm2
  vpermd ymm11, ymm11, ymm3
  vmulps ymm6, ymm11, ymm6
  vpbroadcastd ymm11, dword ptr [rcx + 4]
  vpsrlvd ymm11, ymm11, ymm2
  vpermd ymm11, ymm11, ymm3
  vmulps ymm7, ymm11, ymm7
  vpbroadcastd ymm11, dword ptr [rcx + 8]
  vpsrlvd ymm11, ymm11, ymm2
  vpermd ymm11, ymm11, ymm3
  vmulps ymm8, ymm11, ymm8
  vpbroadcastd ymm11, dword ptr [rcx + 12]
  vpsrlvd ymm11, ymm11, ymm2
  vpermd ymm11, ymm11, ymm3
  vmulps ymm9, ymm11, ymm9
  vbroadcastss ymm11, xmm10
  vmulps ymm6, ymm11, ymm6
  vmovshdup xmm11, xmm10
  vbroadcastss ymm11, xmm11
  vmulps ymm7, ymm11, ymm7
  vshufpd xmm11, xmm10, xmm10, 1
  vbroadcastss ymm11, xmm11
  vfmadd213ps ymm11, ymm8, ymm6
  vshufps xmm6, xmm10, xmm10, 255
  vbroadcastss ymm6, xmm6
  vfmadd213ps ymm6, ymm9, ymm7
  vfmadd231ps ymm0, ymm5, ymm11
  vfmadd231ps ymm4, ymm5, ymm6
  add rdx, 34
  add r8, 32
  add rcx, 16
  cmp r8, rax
  jb @LBB0_5
  vaddps ymm0, ymm0, ymm4
  jmp @LBB0_3
@LBB0_1:
  vxorps xmm0, xmm0, xmm0
@LBB0_3:
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vbroadcastss xmm1, dword ptr [rip + LCPI0_3]
  vdpps xmm0, xmm0, xmm1, 241
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  add rsp, 104
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductQ3F8F8E5M2(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
     TAlign4xUInt32=record
      Values:array[0..3] of TPasLLMUInt32;
     end {$ifndef fpc}align 16{$endif};
     TAlign8xUInt32=record
      Values:array[0..7] of TPasLLMUInt32;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_4:TAlign16xUInt8=(Values:(128,0,128,4,128,8,128,12,0,0,0,0,0,0,0,0));
      LCPI0_1:TAlign8xUInt32=(Values:(8,11,14,17,20,23,26,29));
      LCPI0_2:TAlign8xUInt32=(Values:($3f800000,$3f400000,$3f000000,$3e800000,$80000000,$be800000,$bf000000,$bf400000));
      LCPI0_3:TPasLLMUInt32=TPasLLMUInt32($3f800000);
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
{$if true}
  sub rsp, 136
  vmovaps dqword ptr [rsp + 112], xmm13
  vmovaps dqword ptr [rsp + 96], xmm12
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  test r8d, r8d
  jle @LBB0_1
  mov eax, r8d
  vxorps xmm0, xmm0, xmm0
  xor r8d, r8d
  vmovq xmm1, qword ptr [rip + LCPI0_4]
  vmovdqu ymm2, yword ptr [rip + LCPI0_1]
  vmovdqu ymm3, yword ptr [rip + LCPI0_2]
  vxorps xmm4, xmm4, xmm4
  vxorps xmm5, xmm5, xmm5
  vxorps xmm6, xmm6, xmm6
@LBB0_5:
  vpmovzxbw ymm7, dqword ptr [rdx + r8]
  vpmovzxbw ymm8, dqword ptr [rdx + r8 + 16]
  vpsllw ymm9, ymm7, 8
  vcvtph2ps ymm10, xmm9
  vpsllw ymm7, ymm8, 8
  vextracti128 xmm8, ymm9, 1
  vcvtph2ps ymm11, xmm8
  vcvtph2ps ymm8, xmm7
  vmovdqu xmm9, dqword ptr [rcx]
  vpshufb xmm9, xmm9, xmm1
  vcvtph2ps xmm9, xmm9
  vpbroadcastd ymm12, dword ptr [rcx]
  vpsrlvd ymm12, ymm12, ymm2
  vpermd ymm12, ymm12, ymm3
  vbroadcastss ymm13, xmm9
  vmulps ymm12, ymm13, ymm12
  vfmadd231ps ymm0, ymm10, ymm12
  vpbroadcastd ymm10, dword ptr [rcx + 4]
  vpsrlvd ymm10, ymm10, ymm2
  vpermd ymm10, ymm10, ymm3
  vmovshdup xmm12, xmm9
  vbroadcastss ymm12, xmm12
  vmulps ymm10, ymm12, ymm10
  vfmadd231ps ymm4, ymm11, ymm10
  vpbroadcastd ymm10, dword ptr [rcx + 8]
  vpsrlvd ymm10, ymm10, ymm2
  vpermd ymm10, ymm10, ymm3
  vshufpd xmm11, xmm9, xmm9, 1
  vbroadcastss ymm11, xmm11
  vmulps ymm10, ymm11, ymm10
  vfmadd231ps ymm5, ymm8, ymm10
  vpbroadcastd ymm8, dword ptr [rcx + 12]
  vpsrlvd ymm8, ymm8, ymm2
  vpermd ymm8, ymm8, ymm3
  vshufps xmm9, xmm9, xmm9, 255
  vbroadcastss ymm9, xmm9
  vmulps ymm8, ymm9, ymm8
  vextracti128 xmm7, ymm7, 1
  vcvtph2ps ymm7, xmm7
  vfmadd231ps ymm6, ymm7, ymm8
  add r8, 32
  add rcx, 16
  cmp r8, rax
  jb @LBB0_5
  vaddps ymm1, ymm5, ymm6
  vaddps ymm0, ymm4, ymm0
  vaddps ymm0, ymm1, ymm0
  jmp @LBB0_3
@LBB0_1:
  vxorps xmm0, xmm0, xmm0
@LBB0_3:
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vbroadcastss xmm1, dword ptr [rip + LCPI0_3]
  vdpps xmm0, xmm0, xmm1, 241
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  vmovaps xmm12, dqword ptr [rsp + 96]
  vmovaps xmm13, dqword ptr [rsp + 112]
  add rsp, 136
  vzeroupper
 {$else} 
  sub rsp, 104
  vmovdqa dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  test r8d, r8d
  jle @LBB0_1
  mov eax, r8d
  vxorps xmm2, xmm2, xmm2
  xor r8d, r8d
  vmovq xmm0, qword ptr [rip + LCPI0_4]
  vmovdqu ymm1, yword ptr [rip + LCPI0_1]
  vmovdqu ymm3, yword ptr [rip + LCPI0_2]
  vxorps xmm4, xmm4, xmm4
@LBB0_5:
  vpmovzxbw ymm5, dqword ptr [rdx + r8]
  vpmovzxbw ymm6, dqword ptr [rdx + r8 + 16]
  vpsllw ymm5, ymm5, 8
  vcvtph2ps ymm7, xmm5
  vextracti128 xmm5, ymm5, 1
  vcvtph2ps ymm5, xmm5
  vpsllw ymm6, ymm6, 8
  vcvtph2ps ymm8, xmm6
  vextracti128 xmm6, ymm6, 1
  vcvtph2ps ymm6, xmm6
  vmovdqu xmm9, dqword ptr [rcx]
  vpshufb xmm9, xmm9, xmm0
  vcvtph2ps xmm9, xmm9
  vpbroadcastd ymm10, dword ptr [rcx]
  vpsrlvd ymm10, ymm10, ymm1
  vpermd ymm10, ymm10, ymm3
  vpbroadcastd ymm11, dword ptr [rcx + 4]
  vmulps ymm7, ymm10, ymm7
  vpsrlvd ymm10, ymm11, ymm1
  vpermd ymm10, ymm10, ymm3
  vmulps ymm5, ymm10, ymm5
  vpbroadcastd ymm10, dword ptr [rcx + 8]
  vpsrlvd ymm10, ymm10, ymm1
  vpermd ymm10, ymm10, ymm3
  vmulps ymm8, ymm10, ymm8
  vpbroadcastd ymm10, dword ptr [rcx + 12]
  vpsrlvd ymm10, ymm10, ymm1
  vpermd ymm10, ymm10, ymm3
  vmulps ymm6, ymm10, ymm6
  vbroadcastss ymm10, xmm9
  vfmadd213ps ymm10, ymm7, ymm2
  vmovshdup xmm2, xmm9
  vbroadcastss ymm7, xmm2
  vfmadd213ps ymm7, ymm5, ymm4
  vshufpd xmm2, xmm9, xmm9, 1
  vbroadcastss ymm2, xmm2
  vfmadd213ps ymm2, ymm8, ymm10
  vshufps xmm4, xmm9, xmm9, 255
  vbroadcastss ymm4, xmm4
  vfmadd213ps ymm4, ymm6, ymm7
  add r8, 32
  add rcx, 16
  cmp r8, rax
  jb @LBB0_5
  vaddps ymm0, ymm2, ymm4
  jmp @LBB0_3
@LBB0_1:
  vxorps xmm0, xmm0, xmm0
@LBB0_3:
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vbroadcastss xmm1, dword ptr [rip + LCPI0_3]
  vdpps xmm0, xmm0, xmm1, 241
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  add rsp, 104
  vzeroupper
{$ifend}
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductQ40Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const NibbleMask:TPasLLMUInt8=TPasLLMUInt8($0f);                  // Nibble mask, keep lower nibbles
      Q4SignBias:TPasLLMUInt8=TPasLLMUInt8($f8);                 // 0..15 => −8..7 for sign/abs
      PairwiseWordSumOnes:TPasLLMUInt16=TPasLLMUInt16($0001);    // x*1 + y*1 pairwise sum
asm
{$ifndef fpc}
 .noframe
{$endif}
 lea eax,[r8+31]
 test r8d,r8d
 cmovns eax,r8d
 vpxor xmm0,xmm0, xmm0
 cmp r8d,32
 jl @EarlyExit
 sub rsp,40
 vmovdqa dqword ptr [rsp+16],xmm7
 vmovdqa dqword ptr [rsp],xmm6
 sar eax,5
 vpxor xmm0,xmm0,xmm0 
 vpbroadcastb ymm1,byte ptr [rip+NibbleMask]
 vpbroadcastb ymm2,byte ptr [rip+Q4SignBias]
 vpbroadcastw ymm3,word ptr [rip+PairwiseWordSumOnes]
@Loop:
 vmovdqu xmm4,dqword ptr [rcx]
 vpsrlw xmm5,xmm4,4
 vpunpckhbw xmm6,xmm4,xmm5
 vpunpcklbw xmm4,xmm4,xmm5
 vinserti128 ymm4,ymm4,xmm6,1
 vpand ymm4,ymm4,ymm1
 vpaddb ymm4,ymm4,ymm2
 vpinsrw xmm5,xmm0,word ptr [rcx+16],0
 vcvtph2ps xmm5,xmm5
 vpinsrw xmm6,xmm0,word ptr [rdx+32],0
 vcvtph2ps xmm6,xmm6
 vmovdqu ymm7,yword ptr [rdx]
 vmulss xmm5,xmm6,xmm5
 vbroadcastss ymm5,xmm5
 vpsignb ymm6,ymm4,ymm4
 vpsignb ymm4,ymm7,ymm4
 vpmaddubsw ymm4,ymm6,ymm4
 vpmaddwd ymm4,ymm4,ymm3
 vcvtdq2ps ymm4,ymm4
 vfmadd231ps ymm0,ymm5,ymm4
 add rcx,18
 add rdx,34
 dec eax
 jne @Loop
 vmovaps xmm6,dqword ptr [rsp]
 vmovaps xmm7,dqword ptr [rsp+16]
 add rsp,40
@EarlyExit:
 vextracti128 xmm1,ymm0,1
 vaddps xmm0,xmm1,xmm0
 vshufpd xmm1,xmm0,xmm0,1
 vaddps xmm0,xmm1,xmm0
 vmovshdup xmm1,xmm0
 vaddss xmm0,xmm0,xmm1
 vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductQ40NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign32xUInt8=record
      Values:array[0..31] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_1:TAlign32xUInt8=(Values:(129,129,155,178,199,217,233,246,0,10,23,39,57,78,101,127,
                                      129,129,155,178,199,217,233,246,0,10,23,39,57,78,101,127));
      LCPI0_2:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_4:TPasLLMUInt8=TPasLLMUInt8($0f); 
      LCPI0_5:TPasLLMUInt16=TPasLLMUInt16($0001);
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  lea eax, [r8 + 31]
  test r8d, r8d
  cmovns eax, r8d
  vpxor xmm0, xmm0, xmm0
  cmp r8d, 32
  jl @LBB0_4
  sub rsp, 56
  vmovdqa dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovdqa dqword ptr [rsp], xmm6
  sar eax, 5
  vpxor xmm0, xmm0, xmm0
  vpbroadcastb ymm1, byte ptr [rip + LCPI0_4]
  vmovdqu ymm2, yword ptr [rip + LCPI0_1]
  vmovss xmm3, dword ptr [rip + LCPI0_2]
  vpbroadcastw ymm4, word ptr [rip + LCPI0_5]
@LBB0_2:
  vmovdqu xmm5, dqword ptr [rcx]
  vpsrlw xmm6, xmm5, 4
  vpunpckhbw xmm7, xmm5, xmm6
  vpunpcklbw xmm5, xmm5, xmm6
  vinserti128 ymm5, ymm5, xmm7, 1
  vpand ymm5, ymm5, ymm1
  vpshufb ymm5, ymm2, ymm5
  vmovdqu ymm6, yword ptr [rdx]
  vpinsrw xmm7, xmm0, word ptr [rcx + 16], 0
  vcvtph2ps xmm7, xmm7
  vpinsrw xmm8, xmm0, word ptr [rdx + 32], 0
  vcvtph2ps xmm8, xmm8
  vmulss xmm7, xmm8, xmm7
  vmulss xmm7, xmm7, xmm3
  vbroadcastss ymm7, xmm7
  vpsignb ymm8, ymm5, ymm5
  vpsignb ymm5, ymm6, ymm5
  vpmaddubsw ymm5, ymm8, ymm5
  vpmaddwd ymm5, ymm5, ymm4
  vcvtdq2ps ymm5, ymm5
  vfmadd231ps ymm0, ymm7, ymm5
  add rcx, 18
  add rdx, 34
  dec eax
  jne @LBB0_2
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  add rsp, 56
@LBB0_4:
  vextracti128 xmm1, ymm0, 1
  vaddps xmm0, xmm1, xmm0
  vshufpd xmm1, xmm0, xmm0, 1
  vaddps xmm0, xmm1, xmm0
  vmovshdup xmm1, xmm0
  vaddss xmm0, xmm0, xmm1
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductQ41NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign32xUInt8=record
      Values:array[0..31] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_1:TAlign32xUInt8=(Values:(129,129,163,191,215,233,246,253,0,3,10,23,41,65,93,127,
                                      129,129,163,191,215,233,246,253,0,3,10,23,41,65,93,127));
      LCPI0_2:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_4:TPasLLMUInt8=TPasLLMUInt8($0f); 
      LCPI0_5:TPasLLMUInt16=TPasLLMUInt16($0001);
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  lea eax, [r8 + 31]
  test r8d, r8d
  cmovns eax, r8d
  vpxor xmm0, xmm0, xmm0
  cmp r8d, 32
  jl @LBB0_4
  sub rsp, 56
  vmovdqa dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovdqa dqword ptr [rsp], xmm6
  sar eax, 5
  vpxor xmm0, xmm0, xmm0
  vpbroadcastb ymm1, byte ptr [rip + LCPI0_4]
  vmovdqu ymm2, yword ptr [rip + LCPI0_1]
  vmovss xmm3, dword ptr [rip + LCPI0_2]
  vpbroadcastw ymm4, word ptr [rip + LCPI0_5]
@LBB0_2:
  vmovdqu xmm5, dqword ptr [rcx]
  vpsrlw xmm6, xmm5, 4
  vpunpckhbw xmm7, xmm5, xmm6
  vpunpcklbw xmm5, xmm5, xmm6
  vinserti128 ymm5, ymm5, xmm7, 1
  vpand ymm5, ymm5, ymm1
  vpshufb ymm5, ymm2, ymm5
  vmovdqu ymm6, yword ptr [rdx]
  vpinsrw xmm7, xmm0, word ptr [rcx + 16], 0
  vcvtph2ps xmm7, xmm7
  vpinsrw xmm8, xmm0, word ptr [rdx + 32], 0
  vcvtph2ps xmm8, xmm8
  vmulss xmm7, xmm8, xmm7
  vmulss xmm7, xmm7, xmm3
  vbroadcastss ymm7, xmm7
  vpsignb ymm8, ymm5, ymm5
  vpsignb ymm5, ymm6, ymm5
  vpmaddubsw ymm5, ymm8, ymm5
  vpmaddwd ymm5, ymm5, ymm4
  vcvtdq2ps ymm5, ymm5
  vfmadd231ps ymm0, ymm7, ymm5
  add rcx, 18
  add rdx, 34
  dec eax
  jne @LBB0_2
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  add rsp, 56
@LBB0_4:
  vextracti128 xmm1, ymm0, 1
  vaddps xmm0, xmm1, xmm0
  vshufpd xmm1, xmm0, xmm0, 1
  vaddps xmm0, xmm1, xmm0
  vmovshdup xmm1, xmm0
  vaddss xmm0, xmm0, xmm1
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductQ42NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($3e124925);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      LCPI0_2:TAlign16xUInt8=(Values:(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15));
      LCPI0_3:TAlign16xUInt8=(Values:(248,248,248,248,248,248,248,248,248,248,248,248,248,248,248,248));
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  vxorps xmm0, xmm0, xmm0
  cmp r8d, 32
  jl @LBB0_4
  sub rsp, 168
  vmovdqa dqword ptr [rsp + 144], xmm15
  vmovaps dqword ptr [rsp + 128], xmm14
  vmovaps dqword ptr [rsp + 112], xmm13
  vmovaps dqword ptr [rsp + 96], xmm12
  vmovdqa dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  add rdx, 32
  shr r8d, 4
  and r8d, -2
  lea rax, [r8 + 8*r8]
  vxorps xmm0, xmm0, xmm0
  xor r8d, r8d
  vbroadcastss ymm4, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm5, dword ptr [rip + LCPI0_5]
  vmovdqu xmm6, dqword ptr [rip + LCPI0_3]
  vxorps xmm7, xmm7, xmm7
  vxorps xmm8, xmm8, xmm8
  vxorps xmm9, xmm9, xmm9
@LBB0_2:
  movsx r9d, byte ptr [rcx + r8 + 17]
  vxorps xmm15, xmm15, xmm15
  vcvtsi2ss xmm10, xmm15, r9d
  movzx r9d, byte ptr [rcx + r8 + 16]
  vmulss xmm10, xmm10, dword ptr [rip + LCPI0_0]
  vbroadcastss ymm11, xmm10
  vmovss xmm1, dword ptr [rip + LCPI0_1]
  vsubss xmm10, xmm1, xmm10
  vbroadcastss ymm10, xmm10
  vmovdqu xmm12, dqword ptr [rcx + r8]
  vpsrlw xmm13, xmm12, 4
  vmovdqu xmm1, dqword ptr [rip + LCPI0_2]
  vpand xmm12, xmm12, xmm1
  vpand xmm13, xmm13, xmm1
  vpunpcklbw xmm14, xmm12, xmm13
  vpunpckhbw xmm12, xmm12, xmm13
  vpaddb xmm13, xmm14, xmm6
  vpaddb xmm15, xmm12, xmm6
  vpshufd xmm12, xmm13, 238
  vpmovsxbd ymm13, xmm13
  vcvtdq2ps ymm13, ymm13
  vpmovsxbd ymm12, xmm12
  vcvtdq2ps ymm12, ymm12
  vpmovsxbd ymm14, xmm15
  vcvtdq2ps ymm14, ymm14
  vmulps ymm1, ymm13, ymm4
  vmulps ymm2, ymm12, ymm4
  vmulps ymm3, ymm14, ymm4
  vandps ymm12, ymm1, ymm5
  vmulps ymm13, ymm11, ymm1
  vmulps ymm13, ymm13, ymm12
  vandps ymm12, ymm2, ymm5
  vfmadd231ps ymm13, ymm10, ymm1
  vmulps ymm1, ymm11, ymm2
  vmulps ymm12, ymm12, ymm1
  vandps ymm1, ymm3, ymm5
  vfmadd231ps ymm12, ymm10, ymm2
  vmulps ymm2, ymm11, ymm3
  vmulps ymm14, ymm2, ymm1
  vmovd xmm1, r9d
  vpslld xmm1, xmm1, 8
  vcvtph2ps xmm1, xmm1
  vpshufd xmm2, xmm15, 238
  vpmovsxbd ymm2, xmm2
  vcvtdq2ps ymm2, ymm2
  vmulps ymm2, ymm2, ymm4
  vfmadd231ps ymm14, ymm10, ymm3
  vandps ymm3, ymm2, ymm5
  vmulps ymm11, ymm11, ymm2
  vmulps ymm3, ymm11, ymm3
  vpinsrw xmm11, xmm0, word ptr [rdx], 0
  vfmadd231ps ymm3, ymm10, ymm2
  vcvtph2ps xmm2, xmm11
  vmulss xmm1, xmm1, xmm2
  vpmovsxbd ymm2, qword ptr [rdx - 32]
  vcvtdq2ps ymm2, ymm2
  vbroadcastss ymm1, xmm1
  vmulps ymm2, ymm1, ymm2
  vfmadd231ps ymm0, ymm13, ymm2
  vpmovsxbd ymm2, qword ptr [rdx - 24]
  vpmovsxbd ymm10, qword ptr [rdx - 16]
  vcvtdq2ps ymm2, ymm2
  vmulps ymm2, ymm1, ymm2
  vfmadd231ps ymm7, ymm12, ymm2
  vcvtdq2ps ymm2, ymm10
  vmulps ymm2, ymm1, ymm2
  vfmadd231ps ymm8, ymm14, ymm2
  vpmovsxbd ymm2, qword ptr [rdx - 8]
  vcvtdq2ps ymm2, ymm2
  vmulps ymm1, ymm1, ymm2
  vfmadd231ps ymm9, ymm3, ymm1
  add rdx, 34
  add r8, 18
  cmp rax, r8
  jne @LBB0_2
  vaddps ymm1, ymm8, ymm9
  vaddps ymm0, ymm7, ymm0
  vaddps ymm0, ymm1, ymm0
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  vmovaps xmm12, dqword ptr [rsp + 96]
  vmovaps xmm13, dqword ptr [rsp + 112]
  vmovaps xmm14, dqword ptr [rsp + 128]
  vmovaps xmm15, dqword ptr [rsp + 144]
  add rsp, 168
@LBB0_4:
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductQ43NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($3e124925);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      LCPI0_2:TAlign16xUInt8=(Values:(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15));
      LCPI0_3:TAlign16xUInt8=(Values:(248,248,248,248,248,248,248,248,248,248,248,248,248,248,248,248));
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  vxorps xmm0, xmm0, xmm0
  cmp r8d, 32
  jl @LBB0_4
  sub rsp, 168
  vmovdqa dqword ptr [rsp + 144], xmm15
  vmovaps dqword ptr [rsp + 128], xmm14
  vmovaps dqword ptr [rsp + 112], xmm13
  vmovaps dqword ptr [rsp + 96], xmm12
  vmovdqa dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  shr r8d, 5
  add rdx, 32
  lea rax, [r8 + 8*r8]
  lea rax, [r8 + 2*rax]
  vxorps xmm0, xmm0, xmm0
  xor r8d, r8d
  vbroadcastss ymm4, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm5, dword ptr [rip + LCPI0_5]
  vmovdqu xmm6, dqword ptr [rip + LCPI0_3]
  vxorps xmm7, xmm7, xmm7
  vxorps xmm8, xmm8, xmm8
  vxorps xmm9, xmm9, xmm9
@LBB0_2:
  movsx r9d, byte ptr [rcx + r8 + 18]
  vxorps xmm15, xmm15, xmm15
  vcvtsi2ss xmm10, xmm15, r9d
  vmulss xmm10, xmm10, dword ptr [rip + LCPI0_0]
  vbroadcastss ymm11, xmm10
  vmovss xmm1, dword ptr [rip + LCPI0_1]
  vsubss xmm10, xmm1, xmm10
  vbroadcastss ymm10, xmm10
  vmovdqu xmm12, dqword ptr [rcx + r8]
  vpsrlw xmm13, xmm12, 4
  vmovdqu xmm1, dqword ptr [rip + LCPI0_2]
  vpand xmm12, xmm12, xmm1
  vpand xmm13, xmm13, xmm1
  vpunpcklbw xmm14, xmm12, xmm13
  vpunpckhbw xmm12, xmm12, xmm13
  vpaddb xmm13, xmm14, xmm6
  vpaddb xmm15, xmm12, xmm6
  vpshufd xmm12, xmm13, 238
  vpmovsxbd ymm13, xmm13
  vcvtdq2ps ymm13, ymm13
  vpmovsxbd ymm12, xmm12
  vcvtdq2ps ymm12, ymm12
  vpmovsxbd ymm14, xmm15
  vcvtdq2ps ymm14, ymm14
  vmulps ymm1, ymm13, ymm4
  vmulps ymm2, ymm12, ymm4
  vmulps ymm3, ymm14, ymm4
  vandps ymm12, ymm1, ymm5
  vmulps ymm13, ymm11, ymm1
  vmulps ymm13, ymm13, ymm12
  vandps ymm12, ymm2, ymm5
  vfmadd231ps ymm13, ymm10, ymm1
  vmulps ymm1, ymm11, ymm2
  vmulps ymm12, ymm12, ymm1
  vandps ymm1, ymm3, ymm5
  vfmadd231ps ymm12, ymm10, ymm2
  vmulps ymm2, ymm11, ymm3
  vmulps ymm14, ymm2, ymm1
  vpinsrw xmm1, xmm0, word ptr [rcx + r8 + 16], 0
  vcvtph2ps xmm1, xmm1
  vpshufd xmm2, xmm15, 238
  vpmovsxbd ymm2, xmm2
  vcvtdq2ps ymm2, ymm2
  vmulps ymm2, ymm2, ymm4
  vfmadd231ps ymm14, ymm10, ymm3
  vandps ymm3, ymm2, ymm5
  vmulps ymm11, ymm11, ymm2
  vmulps ymm3, ymm11, ymm3
  vpinsrw xmm11, xmm0, word ptr [rdx], 0
  vfmadd231ps ymm3, ymm10, ymm2
  vcvtph2ps xmm2, xmm11
  vmulss xmm1, xmm2, xmm1
  vpmovsxbd ymm2, qword ptr [rdx - 32]
  vcvtdq2ps ymm2, ymm2
  vbroadcastss ymm1, xmm1
  vmulps ymm2, ymm1, ymm2
  vfmadd231ps ymm0, ymm13, ymm2
  vpmovsxbd ymm2, qword ptr [rdx - 24]
  vpmovsxbd ymm10, qword ptr [rdx - 16]
  vcvtdq2ps ymm2, ymm2
  vmulps ymm2, ymm1, ymm2
  vfmadd231ps ymm7, ymm12, ymm2
  vcvtdq2ps ymm2, ymm10
  vmulps ymm2, ymm1, ymm2
  vfmadd231ps ymm8, ymm14, ymm2
  vpmovsxbd ymm2, qword ptr [rdx - 8]
  vcvtdq2ps ymm2, ymm2
  vmulps ymm1, ymm1, ymm2
  vfmadd231ps ymm9, ymm3, ymm1
  add rdx, 34
  add r8, 19
  cmp rax, r8
  jne @LBB0_2
  vaddps ymm1, ymm8, ymm9
  vaddps ymm0, ymm7, ymm0
  vaddps ymm0, ymm1, ymm0
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  vmovaps xmm12, dqword ptr [rsp + 96]
  vmovaps xmm13, dqword ptr [rsp + 112]
  vmovaps xmm14, dqword ptr [rsp + 128]
  vmovaps xmm15, dqword ptr [rsp + 144]
  add rsp, 168
@LBB0_4:
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductQ80Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const One:TPasLLMUInt16=1;
asm
{$ifndef fpc}
 .noframe
{$endif}
 test r8d,r8d
 jle @EarlyExit
 xor eax,eax
 vpxor xmm0,xmm0,xmm0
 vpbroadcastw ymm1,word ptr [rip+One]
 xor r9d,r9d
@Loop:
 vmovdqu ymm2,yword ptr [rdx + rax]
 vmovdqu ymm3,yword ptr [rcx + rax]
 vpsignb ymm4,ymm2,ymm2
 vpsignb ymm2,ymm3,ymm2
 vpmaddubsw ymm2,ymm4,ymm2
 vpmaddwd ymm2,ymm2,ymm1
 vcvtdq2ps ymm2,ymm2
 vpinsrw xmm3,xmm0,word ptr [rdx+rax+32],0
 vcvtph2ps xmm3,xmm3
 vpinsrw xmm4,xmm0,word ptr [rcx+rax+32],0
 vcvtph2ps xmm4,xmm4
 vmulss xmm3,xmm4,xmm3
 vbroadcastss ymm3,xmm3
 vfmadd231ps ymm0,ymm2,ymm3
 add r9d,32
 add rax,34
 cmp r9d,r8d
 jl @Loop
 jmp @Done
@EarlyExit:
 vpxor xmm0,xmm0,xmm0
@Done:
 vextracti128 xmm1,ymm0,1
 vaddps xmm0,xmm0,xmm1
 vhaddps xmm0,xmm0,xmm0
 vhaddps xmm0,xmm0,xmm0
 vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductF8E5M2Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
 cmp r8d,31
 jle @EarlyExit
 vxorps xmm3,xmm3,xmm3
 sar r8d,5
 xor r10d,r10d
 vxorps xmm4,xmm4,xmm4
@Loop:
 xor r9d,r9d
 vxorps xmm2,xmm2,xmm2
@InnerLoop:
 movsx eax,byte ptr [rdx+r9]
 vpxor xmm5,xmm5,xmm5
 vcvtsi2ss xmm0,xmm3,eax
 movzx eax,byte ptr [rcx+r9]
 add r9,1
 sal eax,8
 vmovaps xmm1,xmm0
 vpinsrw xmm0,xmm5,eax,0
 vcvtph2ps xmm0,xmm0
 vmulss xmm0,xmm1,xmm0
 vaddss xmm2,xmm2,xmm0
 cmp r9,32
 jne @InnerLoop
 vpinsrw xmm0,xmm5,word ptr [rdx+32],0
 add r10,1
 add rdx,34
 add rcx,32
 vcvtph2ps xmm0,xmm0
 vmulss xmm2,xmm2,xmm0
 vaddss xmm4,xmm4,xmm2
 cmp r8d,r10d
 jg @Loop
 vmovaps xmm0,xmm4
 jmp @Exit
@EarlyExit:
 vxorps xmm4,xmm4,xmm4
 vmovaps xmm0,xmm4
@Exit:
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductF8E5M2F8E5M2(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3f800000); // 1.0 in IEEE 754 single-precision format
asm
{$ifndef fpc}
 .noframe
{$endif}
  sub rsp, 88
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovdqa dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  vxorps xmm0, xmm0, xmm0
  test r8d, r8d
  jle @LBB0_4
  xor eax, eax
  vxorps xmm1, xmm1, xmm1
  vxorps xmm2, xmm2, xmm2
  vxorps xmm3, xmm3, xmm3
@LBB0_2:
  vpmovzxbw ymm4, dqword ptr [rdx + rax]
  vpmovzxbw ymm5, dqword ptr [rdx + rax + 16]
  vpsllw ymm4, ymm4, 8
  vcvtph2ps ymm6, xmm4
  vextracti128 xmm4, ymm4, 1
  vcvtph2ps ymm4, xmm4
  vpsllw ymm5, ymm5, 8
  vcvtph2ps ymm7, xmm5
  vextracti128 xmm5, ymm5, 1
  vcvtph2ps ymm5, xmm5
  vpmovzxbw ymm8, dqword ptr [rcx + rax]
  vpmovzxbw ymm9, dqword ptr [rcx + rax + 16]
  vpsllw ymm8, ymm8, 8
  vpsllw ymm9, ymm9, 8
  vcvtph2ps ymm10, xmm8
  vfmadd231ps ymm0, ymm6, ymm10
  vextracti128 xmm6, ymm8, 1
  vcvtph2ps ymm6, xmm6
  vcvtph2ps ymm8, xmm9
  vfmadd231ps ymm1, ymm4, ymm6
  vextracti128 xmm4, ymm9, 1
  vcvtph2ps ymm4, xmm4
  vfmadd231ps ymm2, ymm7, ymm8
  vfmadd231ps ymm3, ymm5, ymm4
  add rax, 32
  cmp eax, r8d
  jl @LBB0_2
  vaddps ymm2, ymm2, ymm3
  vaddps ymm0, ymm1, ymm0
  vaddps ymm0, ymm2, ymm0
@LBB0_4:
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vbroadcastss xmm1, dword ptr [rip + LCPI0_0]
  vdpps xmm0, xmm0, xmm1, 241
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  add rsp, 88
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductBF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
 cmp r8d,31
 jle @EarlyExit
 push rbp
 sar r8d,5
 xor eax,eax
 vxorps xmm2,xmm2,xmm2
 mov rbp,rsp
 sub rsp,16
 and rsp,-32
 vmovaps dqword ptr [rsp],xmm6
@Loop:
  vmovdqu ymm4,yword ptr [rcx]
  vmovdqu ymm0,yword ptr [rdx]
  add eax,1
  add rcx,64
  vmovdqu ymm3,yword ptr [rcx-32]
  add rdx,34
  vpmovsxbw ymm1,xmm0
  vpmovzxwd ymm6,xmm4
  vextracti128 xmm4,ymm4,1
  vpmovsxwd ymm5,xmm1
  vpslld ymm6,ymm6,16
  vpmovzxwd ymm4,xmm4
  vextracti128 xmm1,ymm1,1
  vpslld ymm4,ymm4,16
  vextracti128 xmm0,ymm0,1
  vcvtdq2ps ymm5,ymm5
  vpmovsxwd ymm1,xmm1
  vpmovsxbw ymm0,xmm0
  vcvtdq2ps ymm1,ymm1
  vmulps ymm1,ymm1,ymm4
  vfmadd132ps ymm5,ymm1,ymm6
  vpxor xmm6,xmm6,xmm6
  vpinsrw xmm4,xmm6,word ptr [rdx-2],0
  vpmovzxwd ymm6,xmm3
  vextracti128 xmm3,ymm3,1
  vpmovsxwd ymm1,xmm0
  vpmovzxwd ymm3,xmm3
  vextracti128 xmm0,ymm0,1
  vcvtdq2ps ymm1,ymm1
  vcvtph2ps xmm4,xmm4
  vpslld ymm3,ymm3,16
  vpslld ymm6,ymm6,16
  vpmovsxwd ymm0,xmm0
  vcvtdq2ps ymm0,ymm0
  vmulps ymm0,ymm0,ymm3
  vfmadd231ps ymm0,ymm1,ymm6
  vaddps ymm0,ymm0,ymm5
  vextractf128 xmm1,ymm0,1
  vaddps xmm0,xmm1,xmm0
  vmovhlps xmm1,xmm0,xmm0
  vaddps xmm1,xmm1,xmm0
  vshufps xmm0,xmm1,xmm1,85
  vaddps xmm0,xmm0,xmm1
  vfmadd231ss xmm2,xmm0,xmm4
 cmp r8d,eax
 jg @Loop
 vzeroupper
 vmovaps xmm6,dqword ptr [rsp]
 vmovaps xmm0,xmm2
 leave
 jmp @Exit
@EarlyExit:
 vxorps xmm2,xmm2,xmm2
 vmovaps xmm0,xmm2
@Exit:
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
 cmp r8d,31
 jle @EarlyExit
 vxorps xmm3,xmm3,xmm3
 sar r8d,5
 xor r10d,r10d
 vxorps xmm4,xmm4,xmm4
@Loop:
 xor eax,eax
 vxorps xmm2,xmm2,xmm2
@InnerLoop:
 movsx r9d,byte ptr [rdx+rax]
 vpxor xmm5,xmm5,xmm5
 vpinsrw xmm1,xmm5,word ptr [rcx+rax*2],0
 add rax,1
 vcvtsi2ss xmm0,xmm3,r9d
 vcvtph2ps xmm1,xmm1
 vmulss xmm0,xmm0,xmm1
 vaddss xmm2,xmm2,xmm0
 cmp rax,32
 jne @InnerLoop
 vpinsrw xmm0,xmm5,word ptr [rdx+32],0
 add r10,1
 add rdx,34
 add rcx,64
 vcvtph2ps xmm0,xmm0
 vmulss xmm2,xmm2,xmm0
 vaddss xmm4,xmm4,xmm2
 cmp r8d,r10d
 jg @Loop
 vmovaps xmm0,xmm4
 jmp @Exit
@EarlyExit:
 vxorps xmm4,xmm4,xmm4
 vmovaps xmm0,xmm4
@Exit:
end;
{$endif}

{$ifdef cpuamd64}
function AMD64DotProductF32Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d,31
  jle @EarlyExit
  sar r8d,5
  xor eax,eax
  vxorps xmm2,xmm2,xmm2
@Loop:
  vmovdqu ymm0,yword ptr [rdx]
  vpxor xmm5,xmm5,xmm5
  add eax,1
  sub rcx,-128
  vpinsrw xmm4,xmm5,word ptr [rdx+32],0
  add rdx,34
  vpmovsxbw ymm1,xmm0
  vextracti128 xmm0,ymm0,1
  vpmovsxwd ymm3,xmm1
  vextracti128 xmm1,ymm1,1
  vpmovsxbw ymm0,xmm0
  vcvtph2ps xmm4,xmm4
  vpmovsxwd ymm1,xmm1
  vcvtdq2ps ymm3,ymm3
  vcvtdq2ps ymm1,ymm1
  vmulps ymm1,ymm1,yword ptr [rcx-96]
  vfmadd132ps ymm3,ymm1,yword ptr [rcx-128]
  vpmovsxwd ymm1,xmm0
  vextracti128 xmm0,ymm0,1
  vpmovsxwd ymm0,xmm0
  vcvtdq2ps ymm1,ymm1
  vcvtdq2ps ymm0,ymm0
  vmulps ymm0,ymm0,yword ptr [rcx-32]
  vfmadd231ps ymm0,ymm1,yword ptr [rcx-64]
  vaddps ymm0,ymm0,ymm3
  vextractf128 xmm1,ymm0,1
  vaddps xmm0,xmm1,xmm0
  vmovhlps xmm1,xmm0,xmm0
  vaddps xmm1,xmm1,xmm0
  vshufps xmm0,xmm1,xmm1,85
  vaddps xmm0,xmm0,xmm1
  vfmadd231ss xmm2,xmm0,xmm4
 cmp r8d,eax
 jg @Loop
 vzeroupper
 vmovaps xmm0,xmm2
 jmp @Exit
@EarlyExit:
 vxorps xmm2,xmm2,xmm2
 vmovaps xmm0,xmm2
@Exit:
end;
{$endif}

{$ifdef cpuamd64}
// Needs AVX2
procedure AMD64RMSNorm(const aO,aX,aWeight:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;aNormEps:TPasLLMFloat); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI0_0:TPasLLMUInt32=$3f800000;
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r9d, r9d
  jle @LBB0_26
  push rsi
  sub rsp, 48
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  vmovss xmm0, dword ptr [rsp + 96]
  mov eax, r9d
  cmp r9d, 3
  ja @LBB0_3
  vxorps xmm1, xmm1, xmm1
  xor r10d, r10d
  jmp @LBB0_12
@LBB0_3:
  cmp r9d, 32
  jae @LBB0_5
  vxorps xmm1, xmm1, xmm1
  xor r10d, r10d
  jmp @LBB0_9
@LBB0_5:
  mov r10d, eax
  and r10d, 2147483616
  mov r11d, eax
  shr r11d, 5
  and r11d, 67108863
  shl r11, 7
  vxorps xmm1, xmm1, xmm1
  xor esi, esi
  vxorps xmm2, xmm2, xmm2
  vxorps xmm3, xmm3, xmm3
  vxorps xmm4, xmm4, xmm4
@LBB0_6:
  vmovups ymm5, yword ptr [rdx + rsi]
  vmovups ymm6, yword ptr [rdx + rsi + 32]
  vmovups ymm7, yword ptr [rdx + rsi + 64]
  vmovups ymm8, yword ptr [rdx + rsi + 96]
  vmulps ymm5, ymm5, ymm5
  vaddps ymm1, ymm5, ymm1
  vmulps ymm5, ymm6, ymm6
  vaddps ymm2, ymm5, ymm2
  vmulps ymm5, ymm7, ymm7
  vaddps ymm3, ymm5, ymm3
  vmulps ymm5, ymm8, ymm8
  vaddps ymm4, ymm5, ymm4
  sub rsi, -128
  cmp r11, rsi
  jne @LBB0_6
  vaddps ymm1, ymm2, ymm1
  vaddps ymm1, ymm3, ymm1
  vaddps ymm1, ymm4, ymm1
  vextractf128 xmm2, ymm1, 1
  vaddps xmm1, xmm1, xmm2
  vshufpd xmm2, xmm1, xmm1, 1
  vaddps xmm1, xmm1, xmm2
  vmovshdup xmm2, xmm1
  vaddss xmm1, xmm1, xmm2
  cmp r10d, eax
  je @LBB0_13
  test al, 28
  je @LBB0_12
@LBB0_9:
  mov r11, r10
  mov r10d, eax
  and r10d, 2147483644
  vxorps xmm2, xmm2, xmm2
  vblendps xmm1, xmm2, xmm1, 1
@LBB0_10:
  vmovups xmm2, dqword ptr [rdx + 4*r11]
  vmulps xmm2, xmm2, xmm2
  vaddps xmm1, xmm2, xmm1
  add r11, 4
  cmp r10, r11
  jne @LBB0_10
  vshufpd xmm2, xmm1, xmm1, 1
  vaddps xmm1, xmm1, xmm2
  vmovshdup xmm2, xmm1
  vaddss xmm1, xmm1, xmm2
  cmp r10d, eax
  je @LBB0_13
@LBB0_12:
  vmovss xmm2, dword ptr [rdx + 4*r10]
  vmulss xmm2, xmm2, xmm2
  vaddss xmm1, xmm2, xmm1
  inc r10
  cmp rax, r10
  jne @LBB0_12
@LBB0_13:
  vcvtsi2ss xmm2, xmm15, r9d
  vdivss xmm1, xmm1, xmm2
  vaddss xmm0, xmm1, xmm0
  vsqrtss xmm0, xmm0, xmm0
  cmp r9d, 8
  jb @LBB0_14
  mov r9, rcx
  sub r9, r8
  cmp r9, 32
  setb r9b
  mov r10, rcx
  sub r10, rdx
  cmp r10, 32
  setb r10b
  or r10b, r9b
  je @LBB0_17
@LBB0_14:
  xor r9d, r9d
@LBB0_20:
  mov r10, r9
  test al, 1
  je @LBB0_22
  vmovss xmm1, dword ptr [rdx + 4*r9]
  vmulss xmm1, xmm1, dword ptr [r8 + 4*r9]
  vdivss xmm1, xmm1, xmm0
  vmovss dword ptr [rcx + 4*r9], xmm1
  mov r10, r9
  or r10, 1
@LBB0_22:
  lea r11, [rax - 1]
  cmp r9, r11
  je @LBB0_25
  vmovss xmm1, dword ptr [rip + LCPI0_0]
  vdivss xmm0, xmm1, xmm0
@LBB0_24:
  vmovss xmm1, dword ptr [rdx + 4*r10]
  vmulss xmm1, xmm1, dword ptr [r8 + 4*r10]
  vmulss xmm1, xmm1, xmm0
  vmovss dword ptr [rcx + 4*r10], xmm1
  vmovss xmm1, dword ptr [rdx + 4*r10 + 4]
  vmulss xmm1, xmm1, dword ptr [r8 + 4*r10 + 4]
  vmulss xmm1, xmm1, xmm0
  vmovss dword ptr [rcx + 4*r10 + 4], xmm1
  add r10, 2
  cmp rax, r10
  jne @LBB0_24
  jmp @LBB0_25
@LBB0_17:
  mov r9d, eax
  and r9d, 2147483640
  vmovss xmm1, dword ptr [rip + LCPI0_0]
  vdivss xmm1, xmm1, xmm0
  vbroadcastss ymm1, xmm1
  xor r10d, r10d
@LBB0_18:
  vmovups ymm2, yword ptr [rdx + 4*r10]
  vmulps ymm2, ymm2, yword ptr [r8 + 4*r10]
  vmulps ymm2, ymm2, ymm1
  vmovups yword ptr [rcx + 4*r10], ymm2
  add r10, 8
  cmp r9, r10
  jne @LBB0_18
  cmp r9d, eax
  jne @LBB0_20
@LBB0_25:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  add rsp, 48
  pop rsi
@LBB0_26:
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
// Needs AVX2
procedure AMD64RMSNormNoWeights(const aO,aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;aNormEps:TPasLLMFloat); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI0_0:TPasLLMUInt32=$3f800000;
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB0_31
  sub rsp, 56
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  mov eax, r8d
  cmp r8d, 3
  ja @LBB0_4
  vxorps xmm0, xmm0, xmm0
  xor r9d, r9d
  jmp @LBB0_3
@LBB0_4:
  cmp r8d, 32
  jae @LBB0_6
  vxorps xmm0, xmm0, xmm0
  xor r9d, r9d
  jmp @LBB0_10
@LBB0_6:
  mov r9d, eax
  and r9d, 2147483616
  mov r10d, eax
  shr r10d, 5
  and r10d, 67108863
  shl r10, 7
  vxorps xmm0, xmm0, xmm0
  xor r11d, r11d
  vxorps xmm1, xmm1, xmm1
  vxorps xmm2, xmm2, xmm2
  vxorps xmm4, xmm4, xmm4
@LBB0_7:
  vmovups ymm5, yword ptr [rdx + r11]
  vmovups ymm6, yword ptr [rdx + r11 + 32]
  vmovups ymm7, yword ptr [rdx + r11 + 64]
  vmovups ymm8, yword ptr [rdx + r11 + 96]
  vfmadd231ps ymm0, ymm5, ymm5
  vfmadd231ps ymm1, ymm6, ymm6
  vfmadd231ps ymm2, ymm7, ymm7
  vfmadd231ps ymm4, ymm8, ymm8
  sub r11, -128
  cmp r10, r11
  jne @LBB0_7
  vaddps ymm0, ymm1, ymm0
  vaddps ymm1, ymm4, ymm2
  vaddps ymm0, ymm1, ymm0
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vshufpd xmm1, xmm0, xmm0, 1
  vaddps xmm0, xmm0, xmm1
  vmovshdup xmm1, xmm0
  vaddss xmm0, xmm0, xmm1
  cmp r9d, eax
  je @LBB0_13
  test al, 28
  je @LBB0_3
@LBB0_10:
  mov r10, r9
  mov r9d, eax
  and r9d, 2147483644
  vxorps xmm1, xmm1, xmm1
  vblendps xmm0, xmm1, xmm0, 1
@LBB0_11:
  vmovups xmm1, dqword ptr [rdx + 4*r10]
  vfmadd231ps xmm0, xmm1, xmm1
  add r10, 4
  cmp r9, r10
  jne @LBB0_11
  vshufpd xmm1, xmm0, xmm0, 1
  vaddps xmm0, xmm0, xmm1
  vmovshdup xmm1, xmm0
  vaddss xmm0, xmm0, xmm1
  cmp r9d, eax
  je @LBB0_13
@LBB0_3:
  vmovss xmm1, dword ptr [rdx + 4*r9]
  vfmadd231ss xmm0, xmm1, xmm1
  inc r9
  cmp rax, r9
  jne @LBB0_3
@LBB0_13:
  vcvtsi2ss xmm1, xmm15, r8d
  vdivss xmm0, xmm0, xmm1
  vaddss xmm0, xmm0, xmm3
  vsqrtss xmm0, xmm0, xmm0
  cmp r8d, 4
  setae r9b
  mov r10, rcx
  sub r10, rdx
  cmp r10, 127
  seta r10b
  test r9b, r10b
  jne @LBB0_21
  xor r8d, r8d
  jmp @LBB0_15
@LBB0_21:
  cmp r8d, 32
  jae @LBB0_23
  xor r8d, r8d
  jmp @LBB0_27
@LBB0_23:
  mov r8d, eax
  and r8d, 2147483616
  vmovss xmm1, dword ptr [rip + LCPI0_0]
  vdivss xmm1, xmm1, xmm0
  vbroadcastss ymm1, xmm1
  xor r9d, r9d
@LBB0_24:
  vmulps ymm2, ymm1, yword ptr [rdx + 4*r9]
  vmulps ymm3, ymm1, yword ptr [rdx + 4*r9 + 32]
  vmulps ymm4, ymm1, yword ptr [rdx + 4*r9 + 64]
  vmulps ymm5, ymm1, yword ptr [rdx + 4*r9 + 96]
  vmovups yword ptr [rcx + 4*r9], ymm2
  vmovups yword ptr [rcx + 4*r9 + 32], ymm3
  vmovups yword ptr [rcx + 4*r9 + 64], ymm4
  vmovups yword ptr [rcx + 4*r9 + 96], ymm5
  add r9, 32
  cmp r8, r9
  jne @LBB0_24
  cmp r8d, eax
  je @LBB0_30
  test al, 28
  je @LBB0_15
@LBB0_27:
  mov r9, r8
  mov r8d, eax
  and r8d, 2147483644
  vmovss xmm1, dword ptr [rip + LCPI0_0]
  vdivss xmm1, xmm1, xmm0
  vbroadcastss xmm1, xmm1
@LBB0_28:
  vmulps xmm2, xmm1, dqword ptr [rdx + 4*r9]
  vmovups dqword ptr [rcx + 4*r9], xmm2
  add r9, 4
  cmp r8, r9
  jne @LBB0_28
  cmp r8d, eax
  je @LBB0_30
@LBB0_15:
  mov r10, rax
  mov r9, r8
  and r10, 3
  je @LBB0_18
  vmovss xmm1, dword ptr [rip + LCPI0_0]
  vdivss xmm1, xmm1, xmm0
  mov r9, r8
@LBB0_17:
  vmulss xmm2, xmm1, dword ptr [rdx + 4*r9]
  vmovss dword ptr [rcx + 4*r9], xmm2
  inc r9
  dec r10
  jne @LBB0_17
@LBB0_18:
  sub r8, rax
  cmp r8, -4
  ja @LBB0_30
  vmovss xmm1, dword ptr [rip + LCPI0_0]
  vdivss xmm0, xmm1, xmm0
@LBB0_20:
  vmulss xmm1, xmm0, dword ptr [rdx + 4*r9]
  vmovss dword ptr [rcx + 4*r9], xmm1
  vmulss xmm1, xmm0, dword ptr [rdx + 4*r9 + 4]
  vmovss dword ptr [rcx + 4*r9 + 4], xmm1
  vmulss xmm1, xmm0, dword ptr [rdx + 4*r9 + 8]
  vmovss dword ptr [rcx + 4*r9 + 8], xmm1
  vmulss xmm1, xmm0, dword ptr [rdx + 4*r9 + 12]
  vmovss dword ptr [rcx + 4*r9 + 12], xmm1
  add r9, 4
  cmp rax, r9
  jne @LBB0_20
@LBB0_30:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  add rsp, 56
@LBB0_31:
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
// Needs AVX2
procedure AMD64ClipFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aMin,aMax:TPasLLMFloat); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test edx, edx
  jle @LBB0_16
  mov eax, edx
  cmp edx, 7
  ja @LBB0_3
  xor edx, edx
  jmp @LBB0_12
@LBB0_3:
  cmp edx, 32
  jae @LBB0_5
  xor edx, edx
  jmp @LBB0_9
@LBB0_5:
  sub rsp, 104
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  mov edx, eax
  and edx, 2147483616
  vbroadcastss ymm0, xmm2
  vbroadcastss ymm1, xmm3
  mov r8d, eax
  shr r8d, 5
  and r8d, 67108863
  shl r8, 7
  lea r9, [rcx + 96]
  xor r10d, r10d
@LBB0_6:
  vmovups ymm4, yword ptr [r9 + r10 - 96]
  vmovups ymm5, yword ptr [r9 + r10 - 64]
  vmovups ymm6, yword ptr [r9 + r10 - 32]
  vmovups ymm7, yword ptr [r9 + r10]
  vcmpltps ymm8, ymm4, ymm0
  vcmpltps ymm9, ymm5, ymm0
  vcmpltps ymm10, ymm6, ymm0
  vcmpltps ymm11, ymm7, ymm0
  vcmpltps ymm4, ymm1, ymm4
  vcmpltps ymm5, ymm1, ymm5
  vcmpltps ymm6, ymm1, ymm6
  vcmpltps ymm7, ymm1, ymm7
  vorps ymm4, ymm8, ymm4
  vorps ymm5, ymm9, ymm5
  vorps ymm6, ymm10, ymm6
  vorps ymm7, ymm11, ymm7
  vblendvps ymm8, ymm1, ymm0, ymm8
  vblendvps ymm9, ymm1, ymm0, ymm9
  vblendvps ymm10, ymm1, ymm0, ymm10
  vblendvps ymm11, ymm1, ymm0, ymm11
  vmaskmovps yword ptr [r9 + r10 - 96], ymm4, ymm8
  vmaskmovps yword ptr [r9 + r10 - 64], ymm5, ymm9
  vmaskmovps yword ptr [r9 + r10 - 32], ymm6, ymm10
  vmaskmovps yword ptr [r9 + r10], ymm7, ymm11
  sub r10, -128
  cmp r8, r10
  jne @LBB0_6
  cmp edx, eax
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  lea rsp, [rsp + 104]
  je @LBB0_16
  test al, 24
  je @LBB0_12
@LBB0_9:
  mov r8, rdx
  mov edx, eax
  and edx, 2147483640
  vbroadcastss ymm0, xmm2
  vbroadcastss ymm1, xmm3
@LBB0_10:
  vmovups ymm4, yword ptr [rcx + 4*r8]
  vcmpltps ymm5, ymm4, ymm0
  vcmpltps ymm4, ymm1, ymm4
  vorps ymm4, ymm5, ymm4
  vblendvps ymm5, ymm1, ymm0, ymm5
  vmaskmovps yword ptr [rcx + 4*r8], ymm4, ymm5
  add r8, 8
  cmp rdx, r8
  jne @LBB0_10
  cmp edx, eax
  jne @LBB0_12
@LBB0_16:
  vzeroupper
  jmp @Exit
@LBB0_14:
  vmovss dword ptr [rcx + 4*rdx], xmm0
@LBB0_15:
  inc rdx
  cmp rax, rdx
  je @LBB0_16
@LBB0_12:
  vmovss xmm1, dword ptr [rcx + 4*rdx]
  vucomiss xmm2, xmm1
  vmovaps xmm0, xmm2
  ja @LBB0_14
  vucomiss xmm1, xmm3
  vmovaps xmm0, xmm3
  ja @LBB0_14
  jmp @LBB0_15
 @Exit:
end;
{$endif}

{$ifdef cpuamd64}
// Needs AVX2
procedure AMD64AddFloats(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB0_18
  mov eax, r8d
  cmp r8d, 3
  jbe @LBB0_2
  lea r9, [rcx + 4*rax]
  lea r10, [rdx + 4*rax]
  cmp rcx, r10
  setb r10b
  cmp rdx, r9
  setb r9b
  test r10b, r9b
  je @LBB0_9
@LBB0_2:
  xor r8d, r8d
@LBB0_3:
  mov r10, rax
  mov r9, r8
  and r10, 3
  je @LBB0_6
  mov r9, r8
@LBB0_5:
  vmovss xmm0, dword ptr [rcx + 4*r9]
  vaddss xmm0, xmm0, dword ptr [rdx + 4*r9]
  vmovss dword ptr [rcx + 4*r9], xmm0
  inc r9
  dec r10
  jne @LBB0_5
@LBB0_6:
  sub r8, rax
  cmp r8, -4
  ja @LBB0_18
@LBB0_7:
  vmovss xmm0, dword ptr [rcx + 4*r9]
  vaddss xmm0, xmm0, dword ptr [rdx + 4*r9]
  vmovss xmm1, dword ptr [rcx + 4*r9 + 4]
  vmovss dword ptr [rcx + 4*r9], xmm0
  vaddss xmm0, xmm1, dword ptr [rdx + 4*r9 + 4]
  vmovss dword ptr [rcx + 4*r9 + 4], xmm0
  vmovss xmm0, dword ptr [rcx + 4*r9 + 8]
  vaddss xmm0, xmm0, dword ptr [rdx + 4*r9 + 8]
  vmovss dword ptr [rcx + 4*r9 + 8], xmm0
  vmovss xmm0, dword ptr [rcx + 4*r9 + 12]
  vaddss xmm0, xmm0, dword ptr [rdx + 4*r9 + 12]
  vmovss dword ptr [rcx + 4*r9 + 12], xmm0
  add r9, 4
  cmp rax, r9
  jne @LBB0_7
@LBB0_18:
  vzeroupper
  jmp @Exit
@LBB0_9:
  cmp r8d, 32
  jae @LBB0_11
  xor r8d, r8d
  jmp @LBB0_15
@LBB0_11:
  mov r8d, eax
  and r8d, 2147483616
  mov r9d, eax
  shr r9d, 5
  and r9d, 67108863
  shl r9, 7
  xor r10d, r10d
@LBB0_12:
  vmovups ymm0, yword ptr [rcx + r10]
  vmovups ymm1, yword ptr [rcx + r10 + 32]
  vmovups ymm2, yword ptr [rcx + r10 + 64]
  vmovups ymm3, yword ptr [rcx + r10 + 96]
  vaddps ymm0, ymm0, yword ptr [rdx + r10]
  vaddps ymm1, ymm1, yword ptr [rdx + r10 + 32]
  vaddps ymm2, ymm2, yword ptr [rdx + r10 + 64]
  vaddps ymm3, ymm3, yword ptr [rdx + r10 + 96]
  vmovups yword ptr [rcx + r10], ymm0
  vmovups yword ptr [rcx + r10 + 32], ymm1
  vmovups yword ptr [rcx + r10 + 64], ymm2
  vmovups yword ptr [rcx + r10 + 96], ymm3
  sub r10, -128
  cmp r9, r10
  jne @LBB0_12
  cmp r8d, eax
  je @LBB0_18
  test al, 28
  je @LBB0_3
@LBB0_15:
  mov r9, r8
  mov r8d, eax
  and r8d, 2147483644
@LBB0_16:
  vmovups xmm0, dqword ptr [rcx + 4*r9]
  vaddps xmm0, xmm0, dqword ptr [rdx + 4*r9]
  vmovups dqword ptr [rcx + 4*r9], xmm0
  add r9, 4
  cmp r8, r9
  jne @LBB0_16
  cmp r8d, eax
  jne @LBB0_3
  jmp @LBB0_18
@Exit:
end;
{$endif}

{$ifdef cpuamd64}
// Needs AVX2
procedure AMD64AddFloatsWithFactor(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB1_17
  mov eax, r8d
  cmp r8d, 3
  jbe @LBB1_2
  lea r9, [rcx + 4*rax]
  lea r10, [rdx + 4*rax]
  cmp rcx, r10
  setb r10b
  cmp rdx, r9
  setb r9b
  test r10b, r9b
  je @LBB1_8
@LBB1_2:
  xor r8d, r8d
@LBB1_3:
  mov r9, r8
  test al, 1
  je @LBB1_5
  vmulss xmm0, xmm3, dword ptr [rdx + 4*r8]
  vaddss xmm0, xmm0, dword ptr [rcx + 4*r8]
  vmovss dword ptr [rcx + 4*r8], xmm0
  mov r9, r8
  or r9, 1
@LBB1_5:
  lea r10, [rax - 1]
  cmp r8, r10
  je @LBB1_17
@LBB1_6:
  vmulss xmm0, xmm3, dword ptr [rdx + 4*r9]
  vaddss xmm0, xmm0, dword ptr [rcx + 4*r9]
  vmovss dword ptr [rcx + 4*r9], xmm0
  vmulss xmm0, xmm3, dword ptr [rdx + 4*r9 + 4]
  vaddss xmm0, xmm0, dword ptr [rcx + 4*r9 + 4]
  vmovss dword ptr [rcx + 4*r9 + 4], xmm0
  add r9, 2
  cmp rax, r9
  jne @LBB1_6
@LBB1_17:
  vzeroupper
  jmp @Exit
@LBB1_8:
  cmp r8d, 32
  jae @LBB1_10
  xor r8d, r8d
  jmp @LBB1_14
@LBB1_10:
  mov r8d, eax
  and r8d, 2147483616
  vbroadcastss ymm0, xmm3
  mov r9d, eax
  shr r9d, 5
  and r9d, 67108863
  shl r9, 7
  xor r10d, r10d
@LBB1_11:
  vmulps ymm1, ymm0, yword ptr [rdx + r10]
  vmulps ymm2, ymm0, yword ptr [rdx + r10 + 32]
  vmulps ymm4, ymm0, yword ptr [rdx + r10 + 64]
  vmulps ymm5, ymm0, yword ptr [rdx + r10 + 96]
  vaddps ymm1, ymm1, yword ptr [rcx + r10]
  vaddps ymm2, ymm2, yword ptr [rcx + r10 + 32]
  vaddps ymm4, ymm4, yword ptr [rcx + r10 + 64]
  vaddps ymm5, ymm5, yword ptr [rcx + r10 + 96]
  vmovups yword ptr [rcx + r10], ymm1
  vmovups yword ptr [rcx + r10 + 32], ymm2
  vmovups yword ptr [rcx + r10 + 64], ymm4
  vmovups yword ptr [rcx + r10 + 96], ymm5
  sub r10, -128
  cmp r9, r10
  jne @LBB1_11
  cmp r8d, eax
  je @LBB1_17
  test al, 28
  je @LBB1_3
@LBB1_14:
  mov r9, r8
  mov r8d, eax
  and r8d, 2147483644
  vbroadcastss xmm0, xmm3
@LBB1_15:
  vmulps xmm1, xmm0, dqword ptr [rdx + 4*r9]
  vaddps xmm1, xmm1, dqword ptr [rcx + 4*r9]
  vmovups dqword ptr [rcx + 4*r9], xmm1
  add r9, 4
  cmp r8, r9
  jne @LBB1_15
  cmp r8d, eax
  jne @LBB1_3
  jmp @LBB1_17
@Exit:
end;
{$endif}

{$ifdef cpuamd64}
function AMD64Exp(f:TPasLLMFloat):TPasLLMFloat; {$ifdef fpc}ms_abi_default;{$endif}
begin
 result:=Exp(f);
end;

// Eight running maxima start with the first quotient. vmaxps with the new value first keeps the running maximum
// where the new value is not larger or is NaN, as the scan does; the lanes meet before the scalar rest.
function AMD64DivideMaximum(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aDivisor:TPasLLMFloat):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  vmovss xmm0, dword ptr [rcx]
  vdivss xmm0, xmm0, xmm2
  vbroadcastss ymm1, xmm2
  vbroadcastss ymm3, xmm0
  xor eax, eax
  mov r8, rdx
  and r8, -8
  jz @Reduce
@Vector:
  vmovups ymm4, yword ptr [rcx + 4*rax]
  vdivps ymm4, ymm4, ymm1
  vmovups yword ptr [rcx + 4*rax], ymm4
  vmaxps ymm3, ymm4, ymm3
  add rax, 8
  cmp rax, r8
  jb @Vector
@Reduce:
  vextractf128 xmm4, ymm3, 1
  vmaxps xmm3, xmm4, xmm3
  vshufps xmm4, xmm3, xmm3, 78
  vmaxps xmm3, xmm4, xmm3
  vshufps xmm4, xmm3, xmm3, 177
  vmaxps xmm3, xmm4, xmm3
@Tail:
  cmp rax, rdx
  jae @Done
  vmovss xmm4, dword ptr [rcx + 4*rax]
  vdivss xmm4, xmm4, xmm2
  vmovss dword ptr [rcx + 4*rax], xmm4
  vmaxss xmm3, xmm4, xmm3
  inc rax
  jmp @Tail
@Done:
  vmovaps xmm0, xmm3
  vzeroupper
end;

function AMD64SequentialSum(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt):TPasLLMFloat; assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  vxorps xmm0, xmm0, xmm0
  xor eax, eax
@Loop:
  cmp rax, rdx
  jge @Done
  vaddss xmm0, xmm0, dword ptr [rcx + 4*rax]
  inc rax
  jmp @Loop
@Done:
end;

procedure AMD64ScaleFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  vbroadcastss ymm1, xmm2
  xor eax, eax
  mov r8, rdx
  and r8, -8
  jz @Tail
@Vector:
  vmulps ymm0, ymm1, yword ptr [rcx + 4*rax]
  vmovups yword ptr [rcx + 4*rax], ymm0
  add rax, 8
  cmp rax, r8
  jb @Vector
@Tail:
  cmp rax, rdx
  jge @Done
  vmulss xmm0, xmm2, dword ptr [rcx + 4*rax]
  vmovss dword ptr [rcx + 4*rax], xmm0
  inc rax
  jmp @Tail
@Done:
  vzeroupper
end;

// Needs AVX2
procedure AMD64SoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI1_0:TPasLLMUInt32=$3f800000;
asm
{$ifndef fpc}
 .noframe
{$endif}
  push r14
  push rsi
  push rdi
  push rbx
  sub rsp, 72
  vmovaps dqword ptr [rsp + 48], xmm7
  vmovaps dqword ptr [rsp + 32], xmm6
  mov edi, edx
  mov rsi, rcx
  vmovss xmm7, dword ptr [rcx]
  mov ebx, edx
  cmp edx, 2
  jl @LBB1_13
  mov edx, 1
  cmp edi, 4
  jbe @LBB1_7
  lea rax, [rbx - 1]
  cmp edi, 33
  jae @LBB1_8
  xor ecx, ecx
  jmp @LBB1_4
@LBB1_13:
  cmp edi, 1
  je @LBB1_14
  jmp @LBB1_29
@LBB1_8:
  mov rcx, rax
  and rcx, -32
  vbroadcastss ymm0, xmm7
  xor edx, edx
  vmovaps ymm1, ymm0
  vmovaps ymm2, ymm0
  vmovaps ymm3, ymm0
@LBB1_9:
  vmaxps ymm0, ymm0, yword ptr [rsi + 4*rdx + 4]
  vmaxps ymm1, ymm1, yword ptr [rsi + 4*rdx + 36]
  vmaxps ymm2, ymm2, yword ptr [rsi + 4*rdx + 68]
  vmaxps ymm3, ymm3, yword ptr [rsi + 4*rdx + 100]
  add rdx, 32
  cmp rcx, rdx
  jne @LBB1_9
  vmaxps ymm0, ymm0, ymm1
  vmaxps ymm1, ymm2, ymm3
  vmaxps ymm0, ymm0, ymm1
  vextractf128 xmm1, ymm0, 1
  vmaxps xmm0, xmm0, xmm1
  vshufpd xmm1, xmm0, xmm0, 1
  vmaxps xmm0, xmm0, xmm1
  vmovshdup xmm1, xmm0
  vmaxss xmm7, xmm0, xmm1
  cmp rax, rcx
  je @LBB1_14
  test al, 28
  je @LBB1_12
@LBB1_4:
  mov r8, rax
  and r8, -4
  lea rdx, [r8 + 1]
  vbroadcastss xmm0, xmm7
@LBB1_5:
  vmaxps xmm0, xmm0, dqword ptr [rsi + 4*rcx + 4]
  add rcx, 4
  cmp r8, rcx
  jne @LBB1_5
  vshufpd xmm1, xmm0, xmm0, 1
  vmaxps xmm0, xmm0, xmm1
  vmovshdup xmm1, xmm0
  vmaxss xmm7, xmm0, xmm1
  cmp rax, r8
  jne @LBB1_7
  jmp @LBB1_14
@LBB1_12:
  or rcx, 1
  mov rdx, rcx
@LBB1_7:
  vmaxss xmm7, xmm7, dword ptr [rsi + 4*rdx]
  inc rdx
  cmp rbx, rdx
  jne @LBB1_7
@LBB1_14:
  vxorps xmm6, xmm6, xmm6
  xor r14d, r14d
@LBB1_15:
  vmovss xmm0, dword ptr [rsi + 4*r14]
  vsubss xmm0, xmm0, xmm7
  vzeroupper
  call AMD64Exp
  vmovss dword ptr [rsi + 4*r14], xmm0
  vaddss xmm6, xmm0, xmm6
  inc r14
  cmp rbx, r14
  jne @LBB1_15
  cmp edi, 3
  ja @LBB1_20
  xor eax, eax
  jmp @LBB1_18
@LBB1_20:
  cmp edi, 32
  jae @LBB1_22
  xor eax, eax
  jmp @LBB1_26
@LBB1_22:
  mov eax, ebx
  and eax, 2147483616
  vmovss xmm0, dword ptr [rip + LCPI1_0]
  vdivss xmm0, xmm0, xmm6
  vbroadcastss ymm0, xmm0
  xor ecx, ecx
@LBB1_23:
  vmulps ymm1, ymm0, yword ptr [rsi + 4*rcx]
  vmulps ymm2, ymm0, yword ptr [rsi + 4*rcx + 32]
  vmulps ymm3, ymm0, yword ptr [rsi + 4*rcx + 64]
  vmulps ymm4, ymm0, yword ptr [rsi + 4*rcx + 96]
  vmovups yword ptr [rsi + 4*rcx], ymm1
  vmovups yword ptr [rsi + 4*rcx + 32], ymm2
  vmovups yword ptr [rsi + 4*rcx + 64], ymm3
  vmovups yword ptr [rsi + 4*rcx + 96], ymm4
  add rcx, 32
  cmp rax, rcx
  jne @LBB1_23
  cmp eax, ebx
  je @LBB1_29
  test bl, 28
  je @LBB1_18
@LBB1_26:
  mov rcx, rax
  mov eax, ebx
  and eax, 2147483644
  vmovss xmm0, dword ptr [rip + LCPI1_0]
  vdivss xmm0, xmm0, xmm6
  vbroadcastss xmm0, xmm0
@LBB1_27:
  vmulps xmm1, xmm0, dqword ptr [rsi + 4*rcx]
  vmovups dqword ptr [rsi + 4*rcx], xmm1
  add rcx, 4
  cmp rax, rcx
  jne @LBB1_27
  cmp eax, ebx
  je @LBB1_29
@LBB1_18:
  vmovss xmm0, dword ptr [rip + LCPI1_0]
  vdivss xmm0, xmm0, xmm6
@LBB1_19:
  vmulss xmm1, xmm0, dword ptr [rsi + 4*rax]
  vmovss dword ptr [rsi + 4*rax], xmm1
  inc rax
  cmp rbx, rax
  jne @LBB1_19
@LBB1_29:
  vmovaps xmm6, dqword ptr [rsp + 32]
  vmovaps xmm7, dqword ptr [rsp + 48]
  add rsp, 72
  pop rbx
  pop rdi
  pop rsi
  pop r14
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
procedure AMD64MatMulQ3F8Q80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xInt8=record
      Values:array[0..15] of TPasLLMInt8;
     end {$ifndef fpc}align 16{$endif};
     TAlign4xInt32=record
      Values:array[0..3] of TPasLLMInt32;
     end {$ifndef fpc}align 16{$endif};
     TAlign8xInt32=record
      Values:array[0..7] of TPasLLMInt32;
     end {$ifndef fpc}align 16{$endif};
const LC0:TAlign16xInt8=(Values:(-1,0,-1,4,-1,8,-1,12,-1,-1,-1,-1,-1,-1,-1,-1));
      LC1:TAlign8xInt32=(Values:(8,11,14,17,20,23,26,29));
      LC2:TAlign8xInt32=(Values:(1065353216,1061158912,1056964608,1048576000,-2147483648,-1098907648,-1090519040,-1086324736));
      LC3:TAlign4xInt32=(Values:(1065353216,1065353216,1065353216,1065353216));
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  push rbp
  mov rbp, rsp
  push r12
  push rdi
  mov rdi, rdx
  push rsi
  push rbx
  sub rsp, 160
  mov edx, dword ptr [rbp+48]
  mov eax, dword ptr [rbp+56]
  and rsp, -32
  vmovaps dqword ptr [rsp], xmm6
  vmovaps dqword ptr [rsp+16], xmm7
  vmovaps dqword ptr [rsp+32], xmm8
  vmovaps dqword ptr [rsp+48], xmm9
  vmovaps dqword ptr [rsp+64], xmm10
  vmovaps dqword ptr [rsp+80], xmm11
  vmovaps dqword ptr [rsp+96], xmm12
  vmovaps dqword ptr [rsp+112], xmm13
  vmovaps dqword ptr [rsp+128], xmm14
  vmovaps dqword ptr [rsp+144], xmm15
  cmp edx, eax
  jg @L10
  test r9d, r9d
  lea ebx, [r9+7]
  db $4c,$63,$d2 // movsx r10, edx
  vmovdqu ymm9, yword ptr [rip+LC1]
  cmovns ebx, r9d
  sub eax, edx
  vmovups ymm8, yword ptr [rip+LC2]
  lea r11, [rcx+r10*4]
  add rax, r10
  sar ebx, 3
  lea rsi, [rcx+4+rax*4]
  lea r12d, [0+rbx*4]
  imul ebx, edx
  sal ebx, 2
@L5:
  test r9d, r9d
  jle @L7
  vxorps xmm13, xmm13, xmm13
  db $4c,$63,$d3 // movsx r10, ebx
  mov rax, rdi
  xor edx, edx
  vmovaps ymm12, ymm13
@L4:
  mov ecx, edx
  vpmovsxbd ymm4, qword ptr [rax+24]
  vpxor xmm6, xmm6, xmm6
  add edx, 32
  sar ecx, 3
  vpinsrw xmm5, xmm6, word ptr [rax+32], 0
  vpmovsxbd ymm6, qword ptr [rax+16]
  add rax, 34
  lea rcx, [r8+rcx*4]
  vcvtdq2ps ymm4, ymm4
  vpmovsxbd ymm10, qword ptr [rax-34]
  vpmovsxbd ymm11, qword ptr [rax-26]
  vmovdqu xmm0, dqword ptr [rcx+r10]
  vcvtdq2ps ymm6, ymm6
  vcvtph2ps xmm5, xmm5
  vbroadcastss ymm5, xmm5
  vcvtdq2ps ymm10, ymm10
  vcvtdq2ps ymm11, ymm11
  vpshufb xmm1, xmm0, dqword ptr [rip+LC0]
  vinserti128 ymm0, ymm0, xmm0, 1
  vpshufd ymm3, ymm0, 0
  vpshufd ymm2, ymm0, 85
  vpshufd ymm7, ymm0, 170
  vcvtph2ps xmm1, xmm1
  vpshufd ymm0, ymm0, 255
  vpsrlvd ymm7, ymm7, ymm9
  vinserti128 ymm1, ymm1, xmm1, 1
  vpsrlvd ymm0, ymm0, ymm9
  vpsrlvd ymm3, ymm3, ymm9
  vpermilps ymm14, ymm1, 85
  vpermps ymm7, ymm7, ymm8
  vpsrlvd ymm2, ymm2, ymm9
  vpermilps ymm15, ymm1, 255
  vmulps ymm6, ymm6, ymm7
  vpermps ymm0, ymm0, ymm8
  vpermps ymm3, ymm3, ymm8
  vmulps ymm4, ymm4, ymm0
  vpermps ymm2, ymm2, ymm8
  vmulps ymm3, ymm10, ymm3
  vpermilps ymm10, ymm1, 0
  vpermilps ymm1, ymm1, 170
  vmulps ymm2, ymm11, ymm2
  vmulps ymm1, ymm1, ymm6
  vmulps ymm4, ymm4, ymm15
  vfmadd132ps ymm3, ymm1, ymm10
  vfmadd132ps ymm2, ymm4, ymm14
  vfmadd231ps ymm12, ymm5, ymm3
  vfmadd231ps ymm13, ymm5, ymm2
  cmp r9d, edx
  jg @L4
  vaddps ymm12, ymm12, ymm13
@L3:
  vextractf128 xmm0, ymm12, 1
  add r11, 4
  add ebx, r12d
  vaddps xmm0, xmm0, xmm12
  vdpps xmm0, xmm0, dqword ptr [rip+LC3], 241
  vmovss dword ptr [r11-4], xmm0
  cmp r11, rsi
  jne @L5
  vzeroupper
@L10:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp+16]
  vmovaps xmm8, dqword ptr [rsp+32]
  vmovaps xmm9, dqword ptr [rsp+48]
  vmovaps xmm10, dqword ptr [rsp+64]
  vmovaps xmm11, dqword ptr [rsp+80]
  vmovaps xmm12, dqword ptr [rsp+96]
  vmovaps xmm13, dqword ptr [rsp+112]
  vmovaps xmm14, dqword ptr [rsp+128]
  vmovaps xmm15, dqword ptr [rsp+144]
  lea rsp, [rbp-32]
  pop rbx
  pop rsi
  pop rdi
  pop r12
  pop rbp
  jmp @Exit
@L7:
  vxorps xmm12, xmm12, xmm12
  jmp @L3
@Exit:
end;

procedure AMD64MatMulQ3F8F8E5M2(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
     TAlign8xUInt32=record
      Values:array[0..7] of TPasLLMUInt32;
     end {$ifndef fpc}align 16{$endif};     
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3f800000); // 1.0
      LCPI0_4:TAlign16xUInt8=(Values:(128,0,128,4,128,8,128,12,0,0,0,0,0,0,0,0));
      LCPI0_2:TAlign8xUInt32=(Values:(8,11,14,17,20,23,26,29));
      LCPI0_3:TAlign8xUInt32=(Values:($3f800000,$3f400000,$3f000000,$3e800000,$80000000,$be800000,$bf000000,$bf400000));
{$ifdef fpc}{$pop}{$endif}
asm
{$if true}
  push rsi
  push rdi
  sub rsp, 152
  vmovaps dqword ptr [rsp + 128], xmm14
  vmovaps dqword ptr [rsp + 112], xmm13
  vmovaps dqword ptr [rsp + 96], xmm12
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  mov eax, dword ptr [rsp + 216]
  mov r10d, dword ptr [rsp + 208]
  lea r11d, [r9 + 7]
  test r9d, r9d
  cmovns r11d, r9d
  mov esi, eax
  sub esi, r10d
  jl @LBB0_15
  test r9d, r9d
  jle @LBB0_6
  sar r11d, 3
  shl r11d, 2
  inc eax
  mov r9d, r9d
  movsxd r10, r10d
  mov r11d, r11d
  mov rsi, r10
  imul rsi, r11
  add r8, rsi
  vmovq xmm0, qword ptr [rip + LCPI0_4]
  vmovdqu ymm1, yword ptr [rip + LCPI0_2]
  vmovdqu ymm2, yword ptr [rip + LCPI0_3]
  vbroadcastss xmm3, dword ptr [rip + LCPI0_0]
@LBB0_3:
  vxorps xmm4, xmm4, xmm4
  mov rsi, r8
  xor edi, edi
  vxorps xmm5, xmm5, xmm5
  vxorps xmm6, xmm6, xmm6
  vxorps xmm7, xmm7, xmm7
@LBB0_4:
  vpmovzxbw ymm8, dqword ptr [rdx + rdi]
  vpmovzxbw ymm9, dqword ptr [rdx + rdi + 16]
  vpsllw ymm10, ymm8, 8
  vcvtph2ps ymm11, xmm10
  vpsllw ymm8, ymm9, 8
  vextracti128 xmm9, ymm10, 1
  vcvtph2ps ymm12, xmm9
  vcvtph2ps ymm9, xmm8
  vmovdqu xmm10, dqword ptr [rsi]
  vpshufb xmm10, xmm10, xmm0
  vcvtph2ps xmm10, xmm10
  vpbroadcastd ymm13, dword ptr [rsi]
  vpsrlvd ymm13, ymm13, ymm1
  vpermd ymm13, ymm13, ymm2
  vbroadcastss ymm14, xmm10
  vmulps ymm13, ymm14, ymm13
  vfmadd231ps ymm4, ymm11, ymm13
  vpbroadcastd ymm11, dword ptr [rsi + 4]
  vpsrlvd ymm11, ymm11, ymm1
  vpermd ymm11, ymm11, ymm2
  vmovshdup xmm13, xmm10
  vbroadcastss ymm13, xmm13
  vmulps ymm11, ymm13, ymm11
  vfmadd231ps ymm5, ymm12, ymm11
  vpbroadcastd ymm11, dword ptr [rsi + 8]
  vpsrlvd ymm11, ymm11, ymm1
  vpermd ymm11, ymm11, ymm2
  vshufpd xmm12, xmm10, xmm10, 1
  vbroadcastss ymm12, xmm12
  vmulps ymm11, ymm12, ymm11
  vfmadd231ps ymm6, ymm9, ymm11
  vpbroadcastd ymm9, dword ptr [rsi + 12]
  vpsrlvd ymm9, ymm9, ymm1
  vpermd ymm9, ymm9, ymm2
  vshufps xmm10, xmm10, xmm10, 255
  vbroadcastss ymm10, xmm10
  vmulps ymm9, ymm10, ymm9
  vextracti128 xmm8, ymm8, 1
  vcvtph2ps ymm8, xmm8
  vfmadd231ps ymm7, ymm8, ymm9
  add rdi, 32
  add rsi, 16
  cmp rdi, r9
  jb @LBB0_4
  vaddps ymm6, ymm6, ymm7
  vaddps ymm4, ymm5, ymm4
  vaddps ymm4, ymm6, ymm4
  vextractf128 xmm5, ymm4, 1
  vaddps xmm4, xmm4, xmm5
  vdpps xmm4, xmm4, xmm3, 241
  vmovss dword ptr [rcx + 4*r10], xmm4
  inc r10
  add r8, r11
  cmp eax, r10d
  jne @LBB0_3
  jmp @LBB0_15
@LBB0_6:
  vbroadcastss xmm0, dword ptr [rip + LCPI0_0]
  vxorps xmm1, xmm1, xmm1
  vdpps xmm0, xmm1, xmm0, 241
  movsxd r9, r10d
  cmp esi, 2
  ja @LBB0_10
  mov r11, r9
  jmp @LBB0_8
@LBB0_10:
  lea rdx, [rsi + 1]
{$ifdef fpc}
  movabs r8, 8589934560
{$else}
  mov r8, 8589934560
{$endif}
  cmp esi, 31
  jae @LBB0_16
  xor r10d, r10d
  jmp @LBB0_12
@LBB0_16:
  mov r10, rdx
  and r10, r8
  vbroadcastss ymm1, xmm0
  lea r11, [rcx + 4*r9]
  add r11, 96
  xor esi, esi
@LBB0_17:
  vmovups yword ptr [r11 + 4*rsi - 96], ymm1
  vmovups yword ptr [r11 + 4*rsi - 64], ymm1
  vmovups yword ptr [r11 + 4*rsi - 32], ymm1
  vmovups yword ptr [r11 + 4*rsi], ymm1
  add rsi, 32
  cmp r10, rsi
  jne @LBB0_17
  cmp rdx, r10
  je @LBB0_15
  test dl, 28
  je @LBB0_20
@LBB0_12:
  add r8, 28
  and r8, rdx
  lea r11, [r8 + r9]
  vbroadcastss xmm1, xmm0
  lea r9, [rcx + 4*r9]
@LBB0_13:
  vmovups dqword ptr [r9 + 4*r10], xmm1
  add r10, 4
  cmp r8, r10
  jne @LBB0_13
  cmp rdx, r8
  jne @LBB0_8
  jmp @LBB0_15
@LBB0_20:
  add r10, r9
  mov r11, r10
@LBB0_8:
  lea rcx, [rcx + 4*r11]
  sub eax, r11d
  inc eax
  xor edx, edx
@LBB0_9:
  vmovss dword ptr [rcx + 4*rdx], xmm0
  inc rdx
  cmp eax, edx
  jne @LBB0_9
@LBB0_15:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  vmovaps xmm12, dqword ptr [rsp + 96]
  vmovaps xmm13, dqword ptr [rsp + 112]
  vmovaps xmm14, dqword ptr [rsp + 128]
  add rsp, 152
  pop rdi
  pop rsi
  vzeroupper
 {$else} 
  push rsi
  push rdi
  sub rsp, 120
  vmovdqa dqword ptr [rsp + 96], xmm12
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  mov eax, dword ptr [rsp + 184]
  mov r10d, dword ptr [rsp + 176]
  lea r11d, [r9 + 7]
  test r9d, r9d
  cmovns r11d, r9d
  mov esi, eax
  sub esi, r10d
  jl @LBB0_15
  test r9d, r9d
  jle @LBB0_6
  sar r11d, 3
  shl r11d, 2
  inc eax
  mov r9d, r9d
  movsxd r10, r10d
  mov r11d, r11d
  mov rsi, r10
  imul rsi, r11
  add r8, rsi
  vmovq xmm0, qword ptr [rip + LCPI0_4]
  vmovdqu ymm1, yword ptr [rip + LCPI0_2]
  vmovdqu ymm2, yword ptr [rip + LCPI0_3]
  vbroadcastss xmm3, dword ptr [rip + LCPI0_0]
@LBB0_3:
  vxorps xmm4, xmm4, xmm4
  mov rsi, r8
  xor edi, edi
  vxorps xmm5, xmm5, xmm5
@LBB0_4:
  vpmovzxbw ymm6, dqword ptr [rdx + rdi]
  vpmovzxbw ymm7, dqword ptr [rdx + rdi + 16]
  vpsllw ymm6, ymm6, 8
  vcvtph2ps ymm8, xmm6
  vextracti128 xmm6, ymm6, 1
  vcvtph2ps ymm6, xmm6
  vpsllw ymm7, ymm7, 8
  vcvtph2ps ymm9, xmm7
  vextracti128 xmm7, ymm7, 1
  vcvtph2ps ymm7, xmm7
  vmovdqu xmm10, dqword ptr [rsi]
  vpshufb xmm10, xmm10, xmm0
  vcvtph2ps xmm10, xmm10
  vpbroadcastd ymm11, dword ptr [rsi]
  vpsrlvd ymm11, ymm11, ymm1
  vpermd ymm11, ymm11, ymm2
  vpbroadcastd ymm12, dword ptr [rsi + 4]
  vmulps ymm8, ymm11, ymm8
  vpsrlvd ymm11, ymm12, ymm1
  vpermd ymm11, ymm11, ymm2
  vmulps ymm6, ymm11, ymm6
  vpbroadcastd ymm11, dword ptr [rsi + 8]
  vpsrlvd ymm11, ymm11, ymm1
  vpermd ymm11, ymm11, ymm2
  vmulps ymm9, ymm11, ymm9
  vpbroadcastd ymm11, dword ptr [rsi + 12]
  vpsrlvd ymm11, ymm11, ymm1
  vpermd ymm11, ymm11, ymm2
  vmulps ymm7, ymm11, ymm7
  vbroadcastss ymm11, xmm10
  vfmadd213ps ymm11, ymm8, ymm4
  vmovshdup xmm4, xmm10
  vbroadcastss ymm8, xmm4
  vfmadd213ps ymm8, ymm6, ymm5
  vshufpd xmm4, xmm10, xmm10, 1
  vbroadcastss ymm4, xmm4
  vfmadd213ps ymm4, ymm9, ymm11
  vshufps xmm5, xmm10, xmm10, 255
  vbroadcastss ymm5, xmm5
  vfmadd213ps ymm5, ymm7, ymm8
  add rdi, 32
  add rsi, 16
  cmp rdi, r9
  jb @LBB0_4
  vaddps ymm4, ymm4, ymm5
  vextractf128 xmm5, ymm4, 1
  vaddps xmm4, xmm4, xmm5
  vdpps xmm4, xmm4, xmm3, 241
  vmovss dword ptr [rcx + 4*r10], xmm4
  inc r10
  add r8, r11
  cmp eax, r10d
  jne @LBB0_3
  jmp @LBB0_15
@LBB0_6:
  vbroadcastss xmm0, dword ptr [rip + LCPI0_0]
  vxorps xmm1, xmm1, xmm1
  vdpps xmm0, xmm1, xmm0, 241
  movsxd r9, r10d
  cmp esi, 2
  ja @LBB0_10
  mov r11, r9
  jmp @LBB0_8
@LBB0_10:
  lea rdx, [rsi + 1]
  movabs r8, 8589934560
  cmp esi, 31
  jae @LBB0_16
  xor r10d, r10d
  jmp @LBB0_12
@LBB0_16:
  mov r10, rdx
  and r10, r8
  vbroadcastss ymm1, xmm0
  lea r11, [rcx + 4*r9]
  add r11, 96
  xor esi, esi
@LBB0_17:
  vmovups yword ptr [r11 + 4*rsi - 96], ymm1
  vmovups yword ptr [r11 + 4*rsi - 64], ymm1
  vmovups yword ptr [r11 + 4*rsi - 32], ymm1
  vmovups yword ptr [r11 + 4*rsi], ymm1
  add rsi, 32
  cmp r10, rsi
  jne @LBB0_17
  cmp rdx, r10
  je @LBB0_15
  test dl, 28
  je @LBB0_20
@LBB0_12:
  add r8, 28
  and r8, rdx
  lea r11, [r8 + r9]
  vbroadcastss xmm1, xmm0
  lea r9, [rcx + 4*r9]
@LBB0_13:
  vmovups dqword ptr [r9 + 4*r10], xmm1
  add r10, 4
  cmp r8, r10
  jne @LBB0_13
  cmp rdx, r8
  jne @LBB0_8
  jmp @LBB0_15
@LBB0_20:
  add r10, r9
  mov r11, r10
@LBB0_8:
  lea rcx, [rcx + 4*r11]
  sub eax, r11d
  inc eax
  xor edx, edx
@LBB0_9:
  vmovss dword ptr [rcx + 4*rdx], xmm0
  inc rdx
  cmp eax, edx
  jne @LBB0_9
@LBB0_15:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  vmovaps xmm12, dqword ptr [rsp + 96]
  add rsp, 120
  pop rdi
  pop rsi
  vzeroupper
{$ifend}
end;

procedure AMD64MatMulQ40Q80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI0_3:TPasLLMUInt8=TPasLLMUInt8($0f); // Nibble mask
      LCPI0_4:TPasLLMUInt8=TPasLLMUInt8($f8); // -8
      LCPI0_5:TPasLLMUInt16=TPasLLMUInt16($0001); // One
asm
{$ifndef fpc}
 .noframe
{$endif}
  push rsi
  push rdi
  push rbx
  sub rsp, 32
  vmovdqa dqword ptr [rsp + 16], xmm7
  vmovdqa dqword ptr [rsp], xmm6
  mov eax, dword ptr [rsp + 104]
  mov r10d, dword ptr [rsp + 96]
  lea r11d, [r9 + 31]
  test r9d, r9d
  cmovns r11d, r9d
  mov esi, eax
  sub esi, r10d
  jl @LBB0_20
  movsxd r10, r10d
  cmp r9d, 31
  jle @LBB0_2
  sar r11d, 5
  lea r9d, [r11 + r11]
  lea r9d, [r9 + 8*r9]
  mov r9d, r9d
  inc eax
  vpbroadcastb ymm0, byte ptr [rip + LCPI0_3]
  vpbroadcastb ymm1, byte ptr [rip + LCPI0_4]
  vpbroadcastw ymm2, word ptr [rip + LCPI0_5]
@LBB0_17:
  mov rsi, r10
  imul rsi, r9
  add rsi, r8
  vxorps xmm3, xmm3, xmm3
  mov edi, r11d
  mov rbx, rdx
@LBB0_18:
  vmovdqu xmm4, dqword ptr [rsi]
  vpsrlw xmm5, xmm4, 4
  vpunpckhbw xmm6, xmm4, xmm5
  vpunpcklbw xmm4, xmm4, xmm5
  vinserti128 ymm4, ymm4, xmm6, 1
  vpand ymm4, ymm4, ymm0
  vpaddb ymm4, ymm4, ymm1
  vpinsrw xmm5, xmm0, word ptr [rsi + 16], 0
  vcvtph2ps xmm5, xmm5
  vpinsrw xmm6, xmm0, word ptr [rbx + 32], 0
  vcvtph2ps xmm6, xmm6
  vmovdqu ymm7, yword ptr [rbx]
  vmulss xmm5, xmm6, xmm5
  vbroadcastss ymm5, xmm5
  vpsignb ymm6, ymm4, ymm4
  vpsignb ymm4, ymm7, ymm4
  vpmaddubsw ymm4, ymm6, ymm4
  vpmaddwd ymm4, ymm4, ymm2
  vcvtdq2ps ymm4, ymm4
  vfmadd231ps ymm3, ymm5, ymm4
  add rsi, 18
  add rbx, 34
  dec edi
  jne @LBB0_18
  vextractf128 xmm4, ymm3, 1
  vaddps xmm3, xmm4, xmm3
  vshufpd xmm4, xmm3, xmm3, 1
  vaddps xmm3, xmm4, xmm3
  vmovshdup xmm4, xmm3
  vaddss xmm3, xmm3, xmm4
  vmovss dword ptr [rcx + 4*r10], xmm3
  inc r10
  cmp eax, r10d
  jne @LBB0_17
  jmp @LBB0_20
@LBB0_2:
  cmp esi, 2
  ja @LBB0_6
  mov r11, r10
  jmp @LBB0_4
@LBB0_6:
  lea rdx, [rsi + 1]
{$ifdef fpc}
  movabs r8, 8589934560
{$else}
  mov r8, 8589934560
{$endif}
  cmp esi, 31
  jae @LBB0_11
  xor r9d, r9d
  jmp @LBB0_8
@LBB0_11:
  mov r9, rdx
  and r9, r8
  lea r11, [rcx + 4*r10]
  add r11, 96
  xor esi, esi
  vpxor xmm0, xmm0, xmm0
@LBB0_12:
  vmovdqu yword ptr [r11 + 4*rsi - 96], ymm0
  vmovdqu yword ptr [r11 + 4*rsi - 64], ymm0
  vmovdqu yword ptr [r11 + 4*rsi - 32], ymm0
  vmovdqu yword ptr [r11 + 4*rsi], ymm0
  add rsi, 32
  cmp r9, rsi
  jne @LBB0_12
  cmp rdx, r9
  je @LBB0_20
  test dl, 28
  je @LBB0_15
@LBB0_8:
  add r8, 28
  and r8, rdx
  lea r11, [r8 + r10]
  lea r10, [rcx + 4*r10]
  vpxor xmm0, xmm0, xmm0
@LBB0_9:
  vmovdqu dqword ptr [r10 + 4*r9], xmm0
  add r9, 4
  cmp r8, r9
  jne @LBB0_9
  cmp rdx, r8
  jne @LBB0_4
  jmp @LBB0_20
@LBB0_15:
  add r9, r10
  mov r11, r9
@LBB0_4:
  lea rcx, [rcx + 4*r11]
  sub eax, r11d
  inc eax
  xor edx, edx
@LBB0_5:
  mov dword ptr [rcx + 4*rdx], 0
  inc rdx
  cmp eax, edx
  jne @LBB0_5
@LBB0_20:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  add rsp, 32
  pop rbx
  pop rdi
  pop rsi
  vzeroupper
end;

procedure AMD64MatMulQ40NLQ80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign32xUInt8=record
      Values:array[0..31] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_1:TAlign32xUInt8=(Values:(129,129,155,178,199,217,233,246,0,10,23,39,57,78,101,127,
                                      129,129,155,178,199,217,233,246,0,10,23,39,57,78,101,127));
      LCPI0_2:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_4:TPasLLMUInt8=TPasLLMUInt8($0f); 
      LCPI0_5:TPasLLMUInt16=TPasLLMUInt16($0001);
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  push rsi
  push rdi
  push rbx
  sub rsp, 48
  vmovdqa dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovdqa dqword ptr [rsp], xmm6
  mov eax, dword ptr [rsp + 120]
  mov r10d, dword ptr [rsp + 112]
  lea r11d, [r9 + 31]
  test r9d, r9d
  cmovns r11d, r9d
  mov esi, eax
  sub esi, r10d
  jl @LBB0_20
  movsxd r10, r10d
  cmp r9d, 31
  jle @LBB0_2
  sar r11d, 5
  lea r9d, [r11 + r11]
  lea r9d, [r9 + 8*r9]
  mov r9d, r9d
  inc eax
  vpbroadcastb ymm0, byte ptr [rip + LCPI0_4]
  vmovdqu ymm1, yword ptr [rip + LCPI0_1]
  vmovss xmm2, dword ptr [rip + LCPI0_2]
  vpbroadcastw ymm3, word ptr [rip + LCPI0_5]
@LBB0_17:
  mov rsi, r10
  imul rsi, r9
  add rsi, r8
  vxorps xmm4, xmm4, xmm4
  mov edi, r11d
  mov rbx, rdx
@LBB0_18:
  vmovdqu xmm5, dqword ptr [rsi]
  vpsrlw xmm6, xmm5, 4
  vpunpckhbw xmm7, xmm5, xmm6
  vpunpcklbw xmm5, xmm5, xmm6
  vinserti128 ymm5, ymm5, xmm7, 1
  vpand ymm5, ymm5, ymm0
  vpshufb ymm5, ymm1, ymm5
  vmovdqu ymm6, yword ptr [rbx]
  vpinsrw xmm7, xmm0, word ptr [rsi + 16], 0
  vcvtph2ps xmm7, xmm7
  vpinsrw xmm8, xmm0, word ptr [rbx + 32], 0
  vcvtph2ps xmm8, xmm8
  vmulss xmm7, xmm8, xmm7
  vmulss xmm7, xmm7, xmm2
  vbroadcastss ymm7, xmm7
  vpsignb ymm8, ymm5, ymm5
  vpsignb ymm5, ymm6, ymm5
  vpmaddubsw ymm5, ymm8, ymm5
  vpmaddwd ymm5, ymm5, ymm3
  vcvtdq2ps ymm5, ymm5
  vfmadd231ps ymm4, ymm7, ymm5
  add rsi, 18
  add rbx, 34
  dec edi
  jne @LBB0_18
  vextractf128 xmm5, ymm4, 1
  vaddps xmm4, xmm5, xmm4
  vshufpd xmm5, xmm4, xmm4, 1
  vaddps xmm4, xmm5, xmm4
  vmovshdup xmm5, xmm4
  vaddss xmm4, xmm4, xmm5
  vmovss dword ptr [rcx + 4*r10], xmm4
  inc r10
  cmp eax, r10d
  jne @LBB0_17
  jmp @LBB0_20
@LBB0_2:
  cmp esi, 2
  ja @LBB0_6
  mov r11, r10
  jmp @LBB0_4
@LBB0_6:
  lea rdx, [rsi + 1]
{$ifdef fpc}
  movabs r8, 8589934560
{$else}
  mov r8, 8589934560
{$endif}
  cmp esi, 31
  jae @LBB0_11
  xor r9d, r9d
  jmp @LBB0_8
@LBB0_11:
  mov r9, rdx
  and r9, r8
  lea r11, [rcx + 4*r10]
  add r11, 96
  xor esi, esi
  vpxor xmm0, xmm0, xmm0
@LBB0_12:
  vmovdqu yword ptr [r11 + 4*rsi - 96], ymm0
  vmovdqu yword ptr [r11 + 4*rsi - 64], ymm0
  vmovdqu yword ptr [r11 + 4*rsi - 32], ymm0
  vmovdqu yword ptr [r11 + 4*rsi], ymm0
  add rsi, 32
  cmp r9, rsi
  jne @LBB0_12
  cmp rdx, r9
  je @LBB0_20
  test dl, 28
  je @LBB0_15
@LBB0_8:
  add r8, 28
  and r8, rdx
  lea r11, [r8 + r10]
  lea r10, [rcx + 4*r10]
  vpxor xmm0, xmm0, xmm0
@LBB0_9:
  vmovdqu dqword ptr [r10 + 4*r9], xmm0
  add r9, 4
  cmp r8, r9
  jne @LBB0_9
  cmp rdx, r8
  jne @LBB0_4
  jmp @LBB0_20
@LBB0_15:
  add r9, r10
  mov r11, r9
@LBB0_4:
  lea rcx, [rcx + 4*r11]
  sub eax, r11d
  inc eax
  xor edx, edx
@LBB0_5:
  mov dword ptr [rcx + 4*rdx], 0
  inc rdx
  cmp eax, edx
  jne @LBB0_5
@LBB0_20:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  add rsp, 48
  pop rbx
  pop rdi
  pop rsi
  vzeroupper
end;

procedure AMD64MatMulQ41NLQ80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign32xUInt8=record
      Values:array[0..31] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
     TAlign32xInt8=record
      Values:array[0..31] of TPasLLMInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_1:TAlign32xInt8=(Values:(-127,-127,-93,-65,-41,-23,-10,-3,0,3,10,23,41,65,93,127,
                                     -127,-127,-93,-65,-41,-23,-10,-3,0,3,10,23,41,65,93,127));
      LCPI0_2:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_4:TPasLLMUInt8=TPasLLMUInt8($0f); 
      LCPI0_5:TPasLLMUInt16=TPasLLMUInt16($0001);
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  push rsi
  push rdi
  push rbx
  sub rsp, 48
  vmovdqa dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovdqa dqword ptr [rsp], xmm6
  mov eax, dword ptr [rsp + 120]
  mov r10d, dword ptr [rsp + 112]
  lea r11d, [r9 + 31]
  test r9d, r9d
  cmovns r11d, r9d
  mov esi, eax
  sub esi, r10d
  jl @LBB0_20
  movsxd r10, r10d
  cmp r9d, 31
  jle @LBB0_2
  sar r11d, 5
  lea r9d, [r11 + r11]
  lea r9d, [r9 + 8*r9]
  mov r9d, r9d
  inc eax
  vpbroadcastb ymm0, byte ptr [rip + LCPI0_4]
  vmovdqu ymm1, yword ptr [rip + LCPI0_1]
  vmovss xmm2, dword ptr [rip + LCPI0_2]
  vpbroadcastw ymm3, word ptr [rip + LCPI0_5]
@LBB0_17:
  mov rsi, r10
  imul rsi, r9
  add rsi, r8
  vxorps xmm4, xmm4, xmm4
  mov edi, r11d
  mov rbx, rdx
@LBB0_18:
  vmovdqu xmm5, dqword ptr [rsi]
  vpsrlw xmm6, xmm5, 4
  vpunpckhbw xmm7, xmm5, xmm6
  vpunpcklbw xmm5, xmm5, xmm6
  vinserti128 ymm5, ymm5, xmm7, 1
  vpand ymm5, ymm5, ymm0
  vpshufb ymm5, ymm1, ymm5
  vmovdqu ymm6, yword ptr [rbx]
  vpinsrw xmm7, xmm0, word ptr [rsi + 16], 0
  vcvtph2ps xmm7, xmm7
  vpinsrw xmm8, xmm0, word ptr [rbx + 32], 0
  vcvtph2ps xmm8, xmm8
  vmulss xmm7, xmm8, xmm7
  vmulss xmm7, xmm7, xmm2
  vbroadcastss ymm7, xmm7
  vpsignb ymm8, ymm5, ymm5
  vpsignb ymm5, ymm6, ymm5
  vpmaddubsw ymm5, ymm8, ymm5
  vpmaddwd ymm5, ymm5, ymm3
  vcvtdq2ps ymm5, ymm5
  vfmadd231ps ymm4, ymm7, ymm5
  add rsi, 18
  add rbx, 34
  dec edi
  jne @LBB0_18
  vextractf128 xmm5, ymm4, 1
  vaddps xmm4, xmm5, xmm4
  vshufpd xmm5, xmm4, xmm4, 1
  vaddps xmm4, xmm5, xmm4
  vmovshdup xmm5, xmm4
  vaddss xmm4, xmm4, xmm5
  vmovss dword ptr [rcx + 4*r10], xmm4
  inc r10
  cmp eax, r10d
  jne @LBB0_17
  jmp @LBB0_20
@LBB0_2:
  cmp esi, 2
  ja @LBB0_6
  mov r11, r10
  jmp @LBB0_4
@LBB0_6:
  lea rdx, [rsi + 1]
{$ifdef fpc}
  movabs r8, 8589934560
{$else}
  mov r8, 8589934560
{$endif}
  cmp esi, 31
  jae @LBB0_11
  xor r9d, r9d
  jmp @LBB0_8
@LBB0_11:
  mov r9, rdx
  and r9, r8
  lea r11, [rcx + 4*r10]
  add r11, 96
  xor esi, esi
  vpxor xmm0, xmm0, xmm0
@LBB0_12:
  vmovdqu yword ptr [r11 + 4*rsi - 96], ymm0
  vmovdqu yword ptr [r11 + 4*rsi - 64], ymm0
  vmovdqu yword ptr [r11 + 4*rsi - 32], ymm0
  vmovdqu yword ptr [r11 + 4*rsi], ymm0
  add rsi, 32
  cmp r9, rsi
  jne @LBB0_12
  cmp rdx, r9
  je @LBB0_20
  test dl, 28
  je @LBB0_15
@LBB0_8:
  add r8, 28
  and r8, rdx
  lea r11, [r8 + r10]
  lea r10, [rcx + 4*r10]
  vpxor xmm0, xmm0, xmm0
@LBB0_9:
  vmovdqu dqword ptr [r10 + 4*r9], xmm0
  add r9, 4
  cmp r8, r9
  jne @LBB0_9
  cmp rdx, r8
  jne @LBB0_4
  jmp @LBB0_20
@LBB0_15:
  add r9, r10
  mov r11, r9
@LBB0_4:
  lea rcx, [rcx + 4*r11]
  sub eax, r11d
  inc eax
  xor edx, edx
@LBB0_5:
  mov dword ptr [rcx + 4*rdx], 0
  inc rdx
  cmp eax, edx
  jne @LBB0_5
@LBB0_20:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  add rsp, 48
  pop rbx
  pop rdi
  pop rsi
  vzeroupper
end;

procedure AMD64MatMulQ42NLQ80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($3e124925);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      LCPI0_2:array[0..15] of TPasLLMUInt8=(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15);
      LCPI0_3:array[0..15] of TPasLLMUInt8=(248,248,248,248,248,248,248,248,248,248,248,248,248,248,248,248);
asm
{$ifndef fpc}
 .noframe
{$endif}
  push rsi
  push rdi
  push rbx
  sub rsp, 224
  vmovaps dqword ptr [rsp + 208], xmm15
  vmovaps dqword ptr [rsp + 192], xmm14
  vmovaps dqword ptr [rsp + 176], xmm13
  vmovaps dqword ptr [rsp + 160], xmm12
  vmovaps dqword ptr [rsp + 144], xmm11
  vmovaps dqword ptr [rsp + 128], xmm10
  vmovaps dqword ptr [rsp + 112], xmm9
  vmovaps dqword ptr [rsp + 96], xmm8
  vmovaps dqword ptr [rsp + 80], xmm7
  vmovaps dqword ptr [rsp + 64], xmm6
  mov eax, dword ptr [rsp + 296]
  mov r10d, dword ptr [rsp + 288]
  lea r11d, [r9 + 31]
  test r9d, r9d
  cmovns r11d, r9d
  mov esi, eax
  sub esi, r10d
  jl @LBB0_13
  cmp r9d, 32
  jl @LBB0_6
  sar r11d, 5
  lea r9d, [r11 + r11]
  lea esi, [r9 + 8*r9]
  movsxd r9, r10d
  mov r10d, esi
  inc eax
  mov r11d, r11d
  mov rsi, r9
  imul rsi, r10
  add r8, rsi
  add r8, 17
  mov rsi, r11
  shl rsi, 5
  lea r11, [rsi + 2*r11]
  vmovss xmm2, dword ptr [rip + LCPI0_0]
  vmovss xmm3, dword ptr [rip + LCPI0_1]
  vmovdqu xmm4, dqword ptr [rip + LCPI0_2]
  vmovdqu xmm5, dqword ptr [rip + LCPI0_3]
  vbroadcastss ymm15, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm6, dword ptr [rip + LCPI0_5]
@LBB0_3:
  vxorps xmm7, xmm7, xmm7
  mov rsi, r8
  xor edi, edi
  vxorps xmm11, xmm11, xmm11
  vxorps xmm8, xmm8, xmm8
  vxorps xmm9, xmm9, xmm9
@LBB0_4:
  vmovups yword ptr [rsp], ymm11
  vmovups yword ptr [rsp + 32], ymm7
  movsx ebx, byte ptr [rsi]
  vxorps xmm13, xmm13, xmm13
  vcvtsi2ss xmm10, xmm13, ebx
  movzx ebx, byte ptr [rsi - 1]
  vmulss xmm10, xmm10, xmm2
  vbroadcastss ymm11, xmm10
  vsubss xmm10, xmm3, xmm10
  vbroadcastss ymm10, xmm10
  vmovdqu xmm12, dqword ptr [rsi - 17]
  vpsrlw xmm13, xmm12, 4
  vpand xmm12, xmm12, xmm4
  vpand xmm13, xmm13, xmm4
  vpunpcklbw xmm14, xmm12, xmm13
  vpunpckhbw xmm12, xmm12, xmm13
  vpaddb xmm13, xmm14, xmm5
  vpaddb xmm7, xmm12, xmm5
  vpshufd xmm12, xmm13, 238
  vpmovsxbd ymm13, xmm13
  vcvtdq2ps ymm13, ymm13
  vpmovsxbd ymm12, xmm12
  vcvtdq2ps ymm12, ymm12
  vpmovsxbd ymm14, xmm7
  vcvtdq2ps ymm14, ymm14
  vmulps ymm0, ymm13, ymm15
  vmulps ymm1, ymm12, ymm15
  vmovdqa xmm5, xmm4
  vmovaps xmm4, xmm3
  vmovaps xmm3, xmm2
  vmulps ymm2, ymm14, ymm15
  vandps ymm12, ymm0, ymm6
  vmulps ymm13, ymm11, ymm0
  vmulps ymm13, ymm13, ymm12
  vandps ymm12, ymm1, ymm6
  vfmadd231ps ymm13, ymm10, ymm0
  vmulps ymm0, ymm11, ymm1
  vmulps ymm12, ymm12, ymm0
  vandps ymm0, ymm2, ymm6
  vfmadd231ps ymm12, ymm10, ymm1
  vmulps ymm1, ymm11, ymm2
  vmulps ymm14, ymm1, ymm0
  vmovd xmm0, ebx
  vpslld xmm0, xmm0, 8
  vcvtph2ps xmm0, xmm0
  vpshufd xmm1, xmm7, 238
  vmovups ymm7, yword ptr [rsp + 32]
  vpmovsxbd ymm1, xmm1
  vcvtdq2ps ymm1, ymm1
  vmulps ymm1, ymm15, ymm1
  vfmadd231ps ymm14, ymm10, ymm2
  vandps ymm2, ymm1, ymm6
  vmulps ymm11, ymm11, ymm1
  vmulps ymm2, ymm11, ymm2
  vpinsrw xmm11, xmm0, word ptr [rdx + rdi + 32], 0
  vfmadd231ps ymm2, ymm10, ymm1
  vcvtph2ps xmm1, xmm11
  vmovups ymm11, yword ptr [rsp]
  vmulss xmm0, xmm0, xmm1
  vpmovsxbd ymm1, qword ptr [rdx + rdi]
  vcvtdq2ps ymm1, ymm1
  vbroadcastss ymm0, xmm0
  vmulps ymm1, ymm0, ymm1
  vfmadd231ps ymm7, ymm13, ymm1
  vpmovsxbd ymm1, qword ptr [rdx + rdi + 8]
  vpmovsxbd ymm10, qword ptr [rdx + rdi + 16]
  vcvtdq2ps ymm1, ymm1
  vmulps ymm1, ymm0, ymm1
  vfmadd231ps ymm11, ymm12, ymm1
  vcvtdq2ps ymm1, ymm10
  vmulps ymm1, ymm0, ymm1
  vfmadd231ps ymm8, ymm14, ymm1
  vpmovsxbd ymm1, qword ptr [rdx + rdi + 24]
  vcvtdq2ps ymm1, ymm1
  vmulps ymm0, ymm0, ymm1
  vfmadd231ps ymm9, ymm2, ymm0
  vmovaps xmm2, xmm3
  vmovaps xmm3, xmm4
  vmovdqa xmm4, xmm5
  vmovdqu xmm5, dqword ptr [rip + LCPI0_3]
  add rdi, 34
  add rsi, 18
  cmp r11, rdi
  jne @LBB0_4
  vaddps ymm0, ymm8, ymm9
  vaddps ymm1, ymm11, ymm7
  vaddps ymm0, ymm0, ymm1
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vmovss dword ptr [rcx + 4*r9], xmm0
  inc r9
  add r8, r10
  cmp eax, r9d
  jne @LBB0_3
  jmp @LBB0_13
@LBB0_6:
  vxorps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  movsxd r9, r10d
  cmp esi, 3
  jae @LBB0_8
  mov r11, r9
  jmp @LBB0_19
@LBB0_8:
  lea rdx, [rsi + 1]
{$ifdef fpc}
  movabs r8, 8589934560
{$else}
  mov r8, 8589934560
{$endif}
  cmp esi, 31
  jae @LBB0_14
  xor r10d, r10d
  jmp @LBB0_10
@LBB0_14:
  mov r10, rdx
  and r10, r8
  vbroadcastss ymm1, xmm0
  lea r11, [rcx + 4*r9]
  add r11, 96
  xor esi, esi
@LBB0_15:
  vmovups yword ptr [r11 + 4*rsi - 96], ymm1
  vmovups yword ptr [r11 + 4*rsi - 64], ymm1
  vmovups yword ptr [r11 + 4*rsi - 32], ymm1
  vmovups yword ptr [r11 + 4*rsi], ymm1
  add rsi, 32
  cmp r10, rsi
  jne @LBB0_15
  cmp rdx, r10
  je @LBB0_13
  test dl, 28
  je @LBB0_18
@LBB0_10:
  add r8, 28
  and r8, rdx
  lea r11, [r8 + r9]
  vbroadcastss xmm1, xmm0
  lea r9, [rcx + 4*r9]
@LBB0_11:
  vmovups dqword ptr [r9 + 4*r10], xmm1
  add r10, 4
  cmp r8, r10
  jne @LBB0_11
  cmp rdx, r8
  je @LBB0_13
@LBB0_19:
  lea rcx, [rcx + 4*r11]
  sub eax, r11d
  inc eax
  xor edx, edx
@LBB0_20:
  vmovss dword ptr [rcx + 4*rdx], xmm0
  inc rdx
  cmp eax, edx
  jne @LBB0_20
@LBB0_13:
  vmovaps xmm6, dqword ptr [rsp + 64]
  vmovaps xmm7, dqword ptr [rsp + 80]
  vmovaps xmm8, dqword ptr [rsp + 96]
  vmovaps xmm9, dqword ptr [rsp + 112]
  vmovaps xmm10, dqword ptr [rsp + 128]
  vmovaps xmm11, dqword ptr [rsp + 144]
  vmovaps xmm12, dqword ptr [rsp + 160]
  vmovaps xmm13, dqword ptr [rsp + 176]
  vmovaps xmm14, dqword ptr [rsp + 192]
  vmovaps xmm15, dqword ptr [rsp + 208]
  add rsp, 224
  pop rbx
  pop rdi
  pop rsi
  vzeroupper
  jmp @Exit
@LBB0_18:
  add r10, r9
  mov r11, r10
  jmp @LBB0_19
@Exit:
end;

procedure AMD64MatMulQ43NLQ80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($3e124925);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      LCPI0_2:array[0..15] of TPasLLMUInt8=(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15);
      LCPI0_3:array[0..15] of TPasLLMUInt8=(248,248,248,248,248,248,248,248,248,248,248,248,248,248,248,248);
asm
{$ifndef fpc}
 .noframe
{$endif}
  push rsi
  push rdi
  push rbx
  sub rsp, 192
  vmovdqa dqword ptr [rsp + 176], xmm15
  vmovaps dqword ptr [rsp + 160], xmm14
  vmovaps dqword ptr [rsp + 144], xmm13
  vmovaps dqword ptr [rsp + 128], xmm12
  vmovaps dqword ptr [rsp + 112], xmm11
  vmovaps dqword ptr [rsp + 96], xmm10
  vmovaps dqword ptr [rsp + 80], xmm9
  vmovaps dqword ptr [rsp + 64], xmm8
  vmovaps dqword ptr [rsp + 48], xmm7
  vmovaps dqword ptr [rsp + 32], xmm6
  mov eax, dword ptr [rsp + 264]
  mov r10d, dword ptr [rsp + 256]
  lea r11d, [r9 + 31]
  test r9d, r9d
  cmovns r11d, r9d
  mov esi, eax
  sub esi, r10d
  jl @LBB0_13
  cmp r9d, 32
  jl @LBB0_6
  sar r11d, 5
  lea r9d, [r11 + 8*r11]
  lea esi, [r11 + 2*r9]
  movsxd r9, r10d
  mov r10d, esi
  inc eax
  mov r11d, r11d
  mov rsi, r9
  imul rsi, r10
  add r8, rsi
  add r8, 18
  mov rsi, r11
  shl rsi, 5
  lea r11, [rsi + 2*r11]
  vmovss xmm2, dword ptr [rip + LCPI0_0]
  vmovss xmm3, dword ptr [rip + LCPI0_1]
  vmovdqu xmm4, dqword ptr [rip + LCPI0_2]
  vmovdqu xmm15, dqword ptr [rip + LCPI0_3]
  vbroadcastss ymm5, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm6, dword ptr [rip + LCPI0_5]
@LBB0_3:
  vxorps xmm7, xmm7, xmm7
  mov rsi, r8
  xor edi, edi
  vxorps xmm11, xmm11, xmm11
  vxorps xmm8, xmm8, xmm8
  vxorps xmm9, xmm9, xmm9
@LBB0_4:
  vmovups yword ptr [rsp], ymm11
  movsx ebx, byte ptr [rsi]
  vxorps xmm13, xmm13, xmm13
  vcvtsi2ss xmm10, xmm13, ebx
  vmulss xmm10, xmm10, xmm2
  vbroadcastss ymm11, xmm10
  vsubss xmm10, xmm3, xmm10
  vbroadcastss ymm10, xmm10
  vmovdqu xmm12, dqword ptr [rsi - 18]
  vpsrlw xmm13, xmm12, 4
  vpand xmm12, xmm12, xmm4
  vpand xmm13, xmm13, xmm4
  vpunpcklbw xmm14, xmm12, xmm13
  vpunpckhbw xmm12, xmm12, xmm13
  vpaddb xmm13, xmm14, xmm15
  vmovaps ymm4, ymm7
  vmovdqa xmm7, xmm15
  vpaddb xmm15, xmm12, xmm15
  vpshufd xmm12, xmm13, 238
  vpmovsxbd ymm13, xmm13
  vcvtdq2ps ymm13, ymm13
  vpmovsxbd ymm12, xmm12
  vcvtdq2ps ymm12, ymm12
  vpmovsxbd ymm14, xmm15
  vcvtdq2ps ymm14, ymm14
  vmulps ymm0, ymm13, ymm5
  vmulps ymm1, ymm12, ymm5
  vmovaps xmm3, xmm2
  vmulps ymm2, ymm14, ymm5
  vandps ymm12, ymm0, ymm6
  vmulps ymm13, ymm11, ymm0
  vmulps ymm13, ymm13, ymm12
  vandps ymm12, ymm1, ymm6
  vfmadd231ps ymm13, ymm10, ymm0
  vmulps ymm0, ymm11, ymm1
  vmulps ymm12, ymm12, ymm0
  vandps ymm0, ymm2, ymm6
  vfmadd231ps ymm12, ymm10, ymm1
  vmulps ymm1, ymm11, ymm2
  vmulps ymm14, ymm1, ymm0
  vpinsrw xmm0, xmm0, word ptr [rsi - 2], 0
  vcvtph2ps xmm0, xmm0
  vpshufd xmm1, xmm15, 238
  vmovdqa xmm15, xmm7
  vmovaps ymm7, ymm4
  vpmovsxbd ymm1, xmm1
  vcvtdq2ps ymm1, ymm1
  vmulps ymm1, ymm1, ymm5
  vfmadd231ps ymm14, ymm10, ymm2
  vandps ymm2, ymm1, ymm6
  vmulps ymm11, ymm11, ymm1
  vmulps ymm2, ymm11, ymm2
  vpinsrw xmm11, xmm0, word ptr [rdx + rdi + 32], 0
  vfmadd231ps ymm2, ymm10, ymm1
  vcvtph2ps xmm1, xmm11
  vmovups ymm11, yword ptr [rsp]
  vmulss xmm0, xmm1, xmm0
  vpmovsxbd ymm1, qword ptr [rdx + rdi]
  vcvtdq2ps ymm1, ymm1
  vbroadcastss ymm0, xmm0
  vmulps ymm1, ymm0, ymm1
  vfmadd231ps ymm7, ymm13, ymm1
  vpmovsxbd ymm1, qword ptr [rdx + rdi + 8]
  vpmovsxbd ymm10, qword ptr [rdx + rdi + 16]
  vcvtdq2ps ymm1, ymm1
  vmulps ymm1, ymm0, ymm1
  vfmadd231ps ymm11, ymm12, ymm1
  vcvtdq2ps ymm1, ymm10
  vmulps ymm1, ymm0, ymm1
  vfmadd231ps ymm8, ymm14, ymm1
  vpmovsxbd ymm1, qword ptr [rdx + rdi + 24]
  vcvtdq2ps ymm1, ymm1
  vmulps ymm0, ymm0, ymm1
  vfmadd231ps ymm9, ymm2, ymm0
  vmovaps xmm2, xmm3
  vmovss xmm3, dword ptr [rip + LCPI0_1]
  vmovdqu xmm4, dqword ptr [rip + LCPI0_2]
  add rdi, 34
  add rsi, 19
  cmp r11, rdi
  jne @LBB0_4
  vaddps ymm0, ymm8, ymm9
  vaddps ymm1, ymm11, ymm7
  vaddps ymm0, ymm0, ymm1
  vextractf128 xmm1, ymm0, 1
  vaddps xmm0, xmm0, xmm1
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vmovss dword ptr [rcx + 4*r9], xmm0
  inc r9
  add r8, r10
  cmp eax, r9d
  jne @LBB0_3
  jmp @LBB0_13
@LBB0_6:
  vxorps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  movsxd r9, r10d
  cmp esi, 3
  jae @LBB0_8
  mov r11, r9
  jmp @LBB0_19
@LBB0_8:
  lea rdx, [rsi + 1]
{$ifdef fpc}
  movabs r8, 8589934560
{$else}
  mov r8, 8589934560
{$endif}
  cmp esi, 31
  jae @LBB0_14
  xor r10d, r10d
  jmp @LBB0_10
@LBB0_14:
  mov r10, rdx
  and r10, r8
  vbroadcastss ymm1, xmm0
  lea r11, [rcx + 4*r9]
  add r11, 96
  xor esi, esi
@LBB0_15:
  vmovups yword ptr [r11 + 4*rsi - 96], ymm1
  vmovups yword ptr [r11 + 4*rsi - 64], ymm1
  vmovups yword ptr [r11 + 4*rsi - 32], ymm1
  vmovups yword ptr [r11 + 4*rsi], ymm1
  add rsi, 32
  cmp r10, rsi
  jne @LBB0_15
  cmp rdx, r10
  je @LBB0_13
  test dl, 28
  je @LBB0_18
@LBB0_10:
  add r8, 28
  and r8, rdx
  lea r11, [r8 + r9]
  vbroadcastss xmm1, xmm0
  lea r9, [rcx + 4*r9]
@LBB0_11:
  vmovups dqword ptr [r9 + 4*r10], xmm1
  add r10, 4
  cmp r8, r10
  jne @LBB0_11
  cmp rdx, r8
  je @LBB0_13
@LBB0_19:
  lea rcx, [rcx + 4*r11]
  sub eax, r11d
  inc eax
  xor edx, edx
@LBB0_20:
  vmovss dword ptr [rcx + 4*rdx], xmm0
  inc rdx
  cmp eax, edx
  jne @LBB0_20
@LBB0_13:
  vmovaps xmm6, dqword ptr [rsp + 32]
  vmovaps xmm7, dqword ptr [rsp + 48]
  vmovaps xmm8, dqword ptr [rsp + 64]
  vmovaps xmm9, dqword ptr [rsp + 80]
  vmovaps xmm10, dqword ptr [rsp + 96]
  vmovaps xmm11, dqword ptr [rsp + 112]
  vmovaps xmm12, dqword ptr [rsp + 128]
  vmovaps xmm13, dqword ptr [rsp + 144]
  vmovaps xmm14, dqword ptr [rsp + 160]
  vmovaps xmm15, dqword ptr [rsp + 176]
  add rsp, 192
  pop rbx
  pop rdi
  pop rsi
  vzeroupper
  jmp @Exit
@LBB0_18:
  add r10, r9
  mov r11, r10
  jmp @LBB0_19
@Exit:
end;

procedure AMD64MatMulQ80Q80(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const One:TPasLLMUInt16=1;
asm
{$ifndef fpc}
 .noframe
{$endif}
{$if true}
  push rsi
  push rdi
  mov eax, dword ptr [rsp + 64]
  mov r10d, dword ptr [rsp + 56]
  lea r11d, [r9 + 31]
  test r9d, r9d
  cmovns r11d, r9d
  cmp r10d, eax
  jg @LBB0_6
  test r9d, r9d
  jle @LBB0_7
  mov esi, r11d
  sar esi, 5
  and r11d, -32
  lea r11d, [r11 + 2*rsi]
  movsxd r10, r10d
  mov r11d, r11d
  inc eax
  mov rsi, r10
  imul rsi, r11
  add r8, rsi
  vpbroadcastw ymm0, word ptr [rip + One]
@LBB0_3:
  xor esi, esi
  vxorps xmm1, xmm1, xmm1
  xor edi, edi
@LBB0_4:
  vmovdqu ymm2, yword ptr [rdx + rsi]
  vmovdqu ymm3, yword ptr [r8 + rsi]
  vpsignb ymm4, ymm2, ymm2
  vpsignb ymm2, ymm3, ymm2
  vpmaddubsw ymm2, ymm4, ymm2
  vpmaddwd ymm2, ymm2, ymm0
  vcvtdq2ps ymm2, ymm2
  vpinsrw xmm3, xmm0, word ptr [rdx + rsi + 32], 0
  vcvtph2ps xmm3, xmm3
  vpinsrw xmm4, xmm0, word ptr [r8 + rsi + 32], 0
  vcvtph2ps xmm4, xmm4
  vmulss xmm3, xmm4, xmm3
  vbroadcastss ymm3, xmm3
  vfmadd231ps ymm1, ymm2, ymm3
  add edi, 32
  add rsi, 34
  cmp edi, r9d
  jl @LBB0_4
  vextractf128 xmm2, ymm1, 1
  vaddps xmm1, xmm1, xmm2
  vhaddps xmm1, xmm1, xmm1
  vhaddps xmm1, xmm1, xmm1
  vmovss dword ptr [rcx + 4*r10], xmm1
  inc r10
  add r8, r11
  cmp eax, r10d
  jne @LBB0_3
  jmp @LBB0_6
@LBB0_7:
  vxorps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  movsxd rdx, r10d
  lea rcx, [rcx + 4*rdx]
  sub eax, r10d
  inc eax
  xor edx, edx
@LBB0_8:
  vmovss dword ptr [rcx + 4*rdx], xmm0
  inc rdx
  cmp eax, edx
  jne @LBB0_8
@LBB0_6:
  pop rdi
  pop rsi
  vzeroupper
{$else}  
  push rsi
  push rdi
  mov eax, dword ptr [rsp + 64]
  mov r10d, dword ptr [rsp + 56]
  lea r11d, [r9 + 31]
  test r9d, r9d
  cmovns r11d, r9d
  mov esi, eax
  sub esi, r10d
  jl @LBB0_15
  test r9d, r9d
  jle @LBB0_6
  mov esi, r11d
  sar esi, 5
  and r11d, -32
  lea r11d, [r11 + 2*rsi]
  movsxd r10, r10d
  mov r11d, r11d
  inc eax
  mov rsi, r10
  imul rsi, r11
  add r8, rsi
  vpbroadcastw ymm0, word ptr [rip + One]
@LBB0_3:
  xor esi, esi
  vxorps xmm1, xmm1, xmm1
  xor edi, edi
@LBB0_4:
  vmovdqu ymm2, yword ptr [rdx + rsi]
  vmovdqu ymm3, yword ptr [r8 + rsi]
  vpsignb ymm4, ymm2, ymm2
  vpsignb ymm2, ymm3, ymm2
  vpmaddubsw ymm2, ymm4, ymm2
  vpmaddwd ymm2, ymm2, ymm0
  vcvtdq2ps ymm2, ymm2
  vpinsrw xmm3, xmm0, word ptr [rdx + rsi + 32], 0
  vcvtph2ps xmm3, xmm3
  vpinsrw xmm4, xmm0, word ptr [r8 + rsi + 32], 0
  vcvtph2ps xmm4, xmm4
  vmulss xmm3, xmm4, xmm3
  vbroadcastss ymm3, xmm3
  vfmadd231ps ymm1, ymm2, ymm3
  add edi, 32
  add rsi, 34
  cmp edi, r9d
  jl @LBB0_4
  vextractf128 xmm2, ymm1, 1
  vaddps xmm1, xmm1, xmm2
  vhaddps xmm1, xmm1, xmm1
  vhaddps xmm1, xmm1, xmm1
  vmovss dword ptr [rcx + 4*r10], xmm1
  inc r10
  add r8, r11
  cmp eax, r10d
  jne @LBB0_3
  jmp @LBB0_15
@LBB0_6:
  vxorps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  vhaddps xmm0, xmm0, xmm0
  movsxd r9, r10d
  cmp esi, 2
  ja @LBB0_10
  mov r11, r9
  jmp @LBB0_8
@LBB0_10:
  lea rdx, [rsi + 1]
  movabs r8, 8589934560
  cmp esi, 31
  jae @LBB0_16
  xor r10d, r10d
  jmp @LBB0_12
@LBB0_16:
  mov r10, rdx
  and r10, r8
  vbroadcastss ymm1, xmm0
  lea r11, [rcx + 4*r9]
  add r11, 96
  xor esi, esi
@LBB0_17:
  vmovups yword ptr [r11 + 4*rsi - 96], ymm1
  vmovups yword ptr [r11 + 4*rsi - 64], ymm1
  vmovups yword ptr [r11 + 4*rsi - 32], ymm1
  vmovups yword ptr [r11 + 4*rsi], ymm1
  add rsi, 32
  cmp r10, rsi
  jne @LBB0_17
  cmp rdx, r10
  je @LBB0_15
  test dl, 28
  je @LBB0_20
@LBB0_12:
  add r8, 28
  and r8, rdx
  lea r11, [r8 + r9]
  vbroadcastss xmm1, xmm0
  lea r9, [rcx + 4*r9]
@LBB0_13:
  vmovups dqword ptr [r9 + 4*r10], xmm1
  add r10, 4
  cmp r8, r10
  jne @LBB0_13
  cmp rdx, r8
  jne @LBB0_8
  jmp @LBB0_15
@LBB0_20:
  add r10, r9
  mov r11, r10
@LBB0_8:
  lea rcx, [rcx + 4*r11]
  sub eax, r11d
  inc eax
  xor edx, edx
@LBB0_9:
  vmovss dword ptr [rcx + 4*rdx], xmm0
  inc rdx
  cmp eax, edx
  jne @LBB0_9
@LBB0_15:
  pop rdi
  pop rsi
  vzeroupper
{$ifend}  
end;

procedure AMD64MatMulF8E5M2F8E5M2(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3f800000); // 1.0
asm
{$ifndef fpc}
 .noframe
{$endif}
  push rsi
  sub rsp, 96
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovdqa dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  mov eax, dword ptr [rsp + 152]
  mov r11d, dword ptr [rsp + 144]
  mov r10d, eax
  sub r10d, r11d
  jl @LBB0_15
  test r9d, r9d
  jle @LBB0_6
  movsxd r10, r11d
  mov r11d, r9d
  inc eax
  mov rsi, r10
  imul rsi, r11
  add r8, rsi
  vbroadcastss xmm0, dword ptr [rip + LCPI0_0]
@LBB0_3:
  vxorps xmm1, xmm1, xmm1
  xor esi, esi
  vxorps xmm2, xmm2, xmm2
  vxorps xmm3, xmm3, xmm3
  vxorps xmm4, xmm4, xmm4
@LBB0_4:
  vpmovzxbw ymm5, dqword ptr [rdx + rsi]
  vpmovzxbw ymm6, dqword ptr [rdx + rsi + 16]
  vpsllw ymm5, ymm5, 8
  vcvtph2ps ymm7, xmm5
  vextracti128 xmm5, ymm5, 1
  vcvtph2ps ymm5, xmm5
  vpsllw ymm6, ymm6, 8
  vcvtph2ps ymm8, xmm6
  vextracti128 xmm6, ymm6, 1
  vcvtph2ps ymm6, xmm6
  vpmovzxbw ymm9, dqword ptr [r8 + rsi]
  vpmovzxbw ymm10, dqword ptr [r8 + rsi + 16]
  vpsllw ymm9, ymm9, 8
  vpsllw ymm10, ymm10, 8
  vcvtph2ps ymm11, xmm9
  vfmadd231ps ymm1, ymm7, ymm11
  vextracti128 xmm7, ymm9, 1
  vcvtph2ps ymm7, xmm7
  vcvtph2ps ymm9, xmm10
  vfmadd231ps ymm2, ymm5, ymm7
  vextracti128 xmm5, ymm10, 1
  vcvtph2ps ymm5, xmm5
  vfmadd231ps ymm3, ymm8, ymm9
  vfmadd231ps ymm4, ymm6, ymm5
  add rsi, 32
  cmp esi, r9d
  jl @LBB0_4
  vaddps ymm3, ymm3, ymm4
  vaddps ymm1, ymm2, ymm1
  vaddps ymm1, ymm3, ymm1
  vextractf128 xmm2, ymm1, 1
  vaddps xmm1, xmm1, xmm2
  vdpps xmm1, xmm1, xmm0, 241
  vmovss dword ptr [rcx + 4*r10], xmm1
  inc r10
  add r8, r11
  cmp eax, r10d
  jne @LBB0_3
  jmp @LBB0_15
@LBB0_6:
  vbroadcastss xmm0, dword ptr [rip + LCPI0_0]
  vxorps xmm1, xmm1, xmm1
  vdpps xmm0, xmm1, xmm0, 241
  movsxd r9, r11d
  cmp r10d, 2
  ja @LBB0_10
  mov r11, r9
  jmp @LBB0_8
@LBB0_10:
  lea rdx, [r10 + 1]
{$ifdef fpc}
  movabs r8, 8589934560
{$else}
  mov r8, 8589934560
{$endif}
  cmp r10d, 31
  jae @LBB0_16
  xor r10d, r10d
  jmp @LBB0_12
@LBB0_16:
  mov r10, rdx
  and r10, r8
  vbroadcastss ymm1, xmm0
  lea r11, [rcx + 4*r9]
  add r11, 96
  xor esi, esi
@LBB0_17:
  vmovups yword ptr [r11 + 4*rsi - 96], ymm1
  vmovups yword ptr [r11 + 4*rsi - 64], ymm1
  vmovups yword ptr [r11 + 4*rsi - 32], ymm1
  vmovups yword ptr [r11 + 4*rsi], ymm1
  add rsi, 32
  cmp r10, rsi
  jne @LBB0_17
  cmp rdx, r10
  je @LBB0_15
  test dl, 28
  je @LBB0_20
@LBB0_12:
  add r8, 28
  and r8, rdx
  lea r11, [r8 + r9]
  vbroadcastss xmm1, xmm0
  lea r9, [rcx + 4*r9]
@LBB0_13:
  vmovups dqword ptr [r9 + 4*r10], xmm1
  add r10, 4
  cmp r8, r10
  jne @LBB0_13
  cmp rdx, r8
  jne @LBB0_8
  jmp @LBB0_15
@LBB0_20:
  add r10, r9
  mov r11, r10
@LBB0_8:
  lea rcx, [rcx + 4*r11]
  sub eax, r11d
  inc eax
  xor edx, edx
@LBB0_9:
  vmovss dword ptr [rcx + 4*rdx], xmm0
  inc rdx
  cmp eax, edx
  jne @LBB0_9
@LBB0_15:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  add rsp, 96
  pop rsi
  vzeroupper
 end;
{$endif}

{$ifdef cpuamd64}
// Needs AVX2
procedure AMD64CachedRoPESingleHeadInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB0_9
  mov eax, r8d
  cmp r8d, 15
  jae @LBB0_3
  xor r8d, r8d
  jmp @LBB0_8
@LBB0_3:
  lea r8, [4*rax - 4]
  and r8, -8
  lea r9, [rcx + r8]
  add r9, 8
  add r8, rdx
  add r8, 8
  cmp rcx, r8
  setb r8b
  cmp rdx, r9
  setb r9b
  test r8b, r9b
  je @LBB0_5
  xor r8d, r8d
  jmp @LBB0_8
@LBB0_5:
  lea r9, [rax - 1]
  shr r9, 1
  inc r9
  mov r10, r9
  and r10, -8
  lea r8, [r10 + r10]
  xor r11d, r11d
@LBB0_6:
  vmovups ymm0, yword ptr [rdx + 8*r11]
  vmovups ymm1, yword ptr [rdx + 8*r11 + 32]
  vshufps ymm2, ymm0, ymm1, 136
  vpermpd ymm2, ymm2, 216
  vshufps ymm0, ymm0, ymm1, 221
  vpermpd ymm0, ymm0, 216
  vmovups ymm1, yword ptr [rcx + 8*r11]
  vmovups ymm3, yword ptr [rcx + 8*r11 + 32]
  vshufps ymm4, ymm1, ymm3, 136
  vpermpd ymm4, ymm4, 216
  vshufps ymm1, ymm1, ymm3, 221
  vpermpd ymm1, ymm1, 216
  vmulps ymm3, ymm4, ymm0
  vmulps ymm5, ymm1, ymm2
  vsubps ymm3, ymm3, ymm5
  vmulps ymm2, ymm4, ymm2
  vmulps ymm0, ymm1, ymm0
  vaddps ymm0, ymm0, ymm2
  vunpckhps ymm1, ymm3, ymm0
  vunpcklps ymm0, ymm3, ymm0
  vperm2f128 ymm2, ymm0, ymm1, 49
  vperm2f128 ymm0, ymm0, ymm1, 32
  vmovups yword ptr [rcx + 8*r11], ymm0
  vmovups yword ptr [rcx + 8*r11 + 32], ymm2
  add r11, 8
  cmp r10, r11
  jne @LBB0_6
  cmp r9, r10
  je @LBB0_9
@LBB0_8:
  vmovss xmm0, dword ptr [rdx + 4*r8]
  vmovss xmm1, dword ptr [rdx + 4*r8 + 4]
  vmovss xmm2, dword ptr [rcx + 4*r8]
  vmovss xmm3, dword ptr [rcx + 4*r8 + 4]
  vmulss xmm4, xmm2, xmm1
  vmulss xmm5, xmm3, xmm0
  vsubss xmm4, xmm4, xmm5
  vmovss dword ptr [rcx + 4*r8], xmm4
  vmulss xmm0, xmm2, xmm0
  vmulss xmm1, xmm3, xmm1
  vaddss xmm0, xmm1, xmm0
  vmovss dword ptr [rcx + 4*r8 + 4], xmm0
  add r8, 2
  cmp r8, rax
  jb @LBB0_8
@LBB0_9:
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
// Needs AVX2
procedure AMD64CachedRoPESingleHeadNonInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  sar r8d, 1
  test r8d, r8d
  jle @LBB0_9
  mov eax, r8d
  lea r9, [rcx + 4*rax]
  cmp r8d, 8
  jae @LBB0_3
  xor r8d, r8d
@LBB0_8:
  vmovss xmm0, dword ptr [rdx + 8*r8]
  vmovss xmm1, dword ptr [rdx + 8*r8 + 4]
  vmovss xmm2, dword ptr [rcx + 4*r8]
  vmovss xmm3, dword ptr [r9 + 4*r8]
  vmulss xmm4, xmm2, xmm1
  vmulss xmm5, xmm3, xmm0
  vsubss xmm4, xmm4, xmm5
  vmovss dword ptr [rcx + 4*r8], xmm4
  vmulss xmm0, xmm2, xmm0
  vmulss xmm1, xmm3, xmm1
  vaddss xmm0, xmm1, xmm0
  vmovss dword ptr [r9 + 4*r8], xmm0
  inc r8
  cmp rax, r8
  jne @LBB0_8
@LBB0_9:
  vzeroupper
  jmp @Exit
@LBB0_3:
  push rsi
  push rbx
  lea r8, [rcx + 8*rax]
  lea r10, [rdx + 8*rax]
  cmp r9, r10
  setb bl
  cmp rdx, r8
  setb sil
  cmp rcx, r10
  setb r10b
  cmp rdx, r9
  setb r11b
  xor r8d, r8d
  test bl, sil
  pop rbx
  pop rsi
  jne @LBB0_8
  and r10b, r11b
  jne @LBB0_8
  mov r8d, eax
  and r8d, 2147483640
  lea r10d, [rax + rax]
  and r10d, -16
  xor r11d, r11d
@LBB0_6:
  vmovups ymm0, yword ptr [rdx + 4*r11]
  vmovups ymm1, yword ptr [rdx + 4*r11 + 32]
  vshufps ymm2, ymm0, ymm1, 136
  vpermpd ymm2, ymm2, 216
  vshufps ymm0, ymm0, ymm1, 221
  vpermpd ymm0, ymm0, 216
  vmovups ymm1, yword ptr [rcx + 2*r11]
  vmovups ymm3, yword ptr [r9 + 2*r11]
  vmulps ymm4, ymm1, ymm0
  vmulps ymm5, ymm3, ymm2
  vsubps ymm4, ymm4, ymm5
  vmovups yword ptr [rcx + 2*r11], ymm4
  vmulps ymm1, ymm1, ymm2
  vmulps ymm0, ymm3, ymm0
  vaddps ymm0, ymm0, ymm1
  vmovups yword ptr [r9 + 2*r11], ymm0
  add r11, 16
  cmp r10, r11
  jne @LBB0_6
  cmp r8d, eax
  jne @LBB0_8
  jmp @LBB0_9
@Exit:
end;
{$endif}

{$ifdef cpuamd64}
procedure AMD64Attention(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI1_0:TPasLLMUInt32=TPasLLMUInt32($ff800000);
      LCPI1_1:TPasLLMUInt32=TPasLLMUInt32($c0400000); 
      LCPI1_2:TPasLLMUInt32=TPasLLMUInt32($bf000000); 
      LCPI1_3:TPasLLMUInt32=TPasLLMUInt32($3f800000); 
asm
{$ifndef fpc}
 .noframe
{$endif}
  push r15
  push r14
  push r13
  push r12
  push rsi
  push rdi
  push rbp
  push rbx
  sub rsp, 168
  vmovaps dqword ptr [rsp + 144], xmm10
  vmovaps dqword ptr [rsp + 128], xmm9
  vmovaps dqword ptr [rsp + 112], xmm8
  vmovaps dqword ptr [rsp + 96], xmm7
  vmovaps dqword ptr [rsp + 80], xmm6
  mov rdi, rdx
  mov edx, dword ptr [rsp + 296]
  mov ebp, dword ptr [rsp + 280]
  test edx, edx
  jle @LBB1_16
  mov eax, dword ptr [rsp + 288]
  mov ebx, edx
  movsxd rsi, eax
  test ebp, ebp
  mov qword ptr [rsp + 72], rcx
  mov qword ptr [rsp + 48], rsi
  jle @LBB1_19
  vcvtsi2ss xmm0, xmm5, ebp
  vrsqrtss xmm1, xmm0, xmm0
  vmulss xmm0, xmm0, xmm1
  vmulss xmm0, xmm0, xmm1
  vaddss xmm0, xmm0, dword ptr [rip + LCPI1_1]
  vmulss xmm1, xmm1, dword ptr [rip + LCPI1_2]
  vmulss xmm0, xmm1, xmm0
  mov eax, ebp
  mov ecx, eax
  and ecx, 2147483616
  mov edx, eax
  and edx, 2147483644
  mov r10d, ebp
  shr r10d, 5
  and r10d, 67108863
  shl r10, 7
  lea r11, [r9 + 96]
  lea r12, [4*rsi]
  vmovss xmm6, dword ptr [rip + LCPI1_0]
  xor r13d, r13d
  vxorps xmm1, xmm1, xmm1
  jmp @LBB1_4
@LBB1_3:
  vmulss xmm2, xmm2, xmm0
  vmovss dword ptr [rdi + 4*r13], xmm2
  vmaxss xmm6, xmm2, xmm6
  inc r13
  add r11, r12
  add r9, r12
  cmp r13, rbx
  je @LBB1_44
@LBB1_4:
  cmp ebp, 4
  jae @LBB1_6
  vxorps xmm2, xmm2, xmm2
  xor esi, esi
  jmp @LBB1_15
@LBB1_6:
  cmp ebp, 32
  jae @LBB1_8
  vxorps xmm2, xmm2, xmm2
  xor r14d, r14d
  jmp @LBB1_12
@LBB1_8:
  vxorps xmm2, xmm2, xmm2
  xor esi, esi
  vxorps xmm3, xmm3, xmm3
  vxorps xmm4, xmm4, xmm4
  vxorps xmm5, xmm5, xmm5
@LBB1_9:
  vmovups ymm7, yword ptr [r11 + rsi - 96]
  vmovups ymm8, yword ptr [r11 + rsi - 64]
  vmovups ymm9, yword ptr [r11 + rsi - 32]
  vmovups ymm10, yword ptr [r11 + rsi]
  vmulps ymm7, ymm7, yword ptr [r8 + rsi]
  vaddps ymm2, ymm7, ymm2
  vmulps ymm7, ymm8, yword ptr [r8 + rsi + 32]
  vaddps ymm3, ymm7, ymm3
  vmulps ymm7, ymm9, yword ptr [r8 + rsi + 64]
  vmulps ymm8, ymm10, yword ptr [r8 + rsi + 96]
  vaddps ymm4, ymm7, ymm4
  vaddps ymm5, ymm8, ymm5
  sub rsi, -128
  cmp r10, rsi
  jne @LBB1_9
  vaddps ymm2, ymm3, ymm2
  vaddps ymm2, ymm4, ymm2
  vaddps ymm2, ymm5, ymm2
  vextractf128 xmm3, ymm2, 1
  vaddps xmm2, xmm2, xmm3
  vshufpd xmm3, xmm2, xmm2, 1
  vaddps xmm2, xmm2, xmm3
  vmovshdup xmm3, xmm2
  vaddss xmm2, xmm2, xmm3
  cmp ecx, eax
  je @LBB1_3
  mov r14, rcx
  mov rsi, rcx
  test al, 28
  je @LBB1_15
@LBB1_12:
  vblendps xmm2, xmm1, xmm2, 1
@LBB1_13:
  vmovups xmm3, dqword ptr [r9 + 4*r14]
  vmulps xmm3, xmm3, dqword ptr [r8 + 4*r14]
  vaddps xmm2, xmm3, xmm2
  add r14, 4
  cmp rdx, r14
  jne @LBB1_13
  vshufpd xmm3, xmm2, xmm2, 1
  vaddps xmm2, xmm2, xmm3
  vmovshdup xmm3, xmm2
  vaddss xmm2, xmm2, xmm3
  mov rsi, rdx
  cmp edx, eax
  je @LBB1_3
@LBB1_15:
  vmovss xmm3, dword ptr [r9 + 4*rsi]
  vmulss xmm3, xmm3, dword ptr [r8 + 4*rsi]
  vaddss xmm2, xmm3, xmm2
  inc rsi
  cmp rax, rsi
  jne @LBB1_15
  jmp @LBB1_3
@LBB1_16:
  test ebp, ebp
  jle @LBB1_80
  mov eax, ebp
  cmp ebp, 3
  ja @LBB1_21
  xor r9d, r9d
  jmp @LBB1_32
@LBB1_19:
  cmp edx, 3
  ja @LBB1_23
  xor eax, eax
  jmp @LBB1_42
@LBB1_21:
  cmp ebp, 32
  jae @LBB1_25
  xor r9d, r9d
  jmp @LBB1_29
@LBB1_23:
  cmp edx, 32
  jae @LBB1_33
  xor eax, eax
  jmp @LBB1_38
@LBB1_25:
  mov r9d, eax
  and r9d, 2147483616
  mov edx, eax
  shr edx, 5
  and edx, 67108863
  shl rdx, 7
  xor r8d, r8d
  vxorps xmm0, xmm0, xmm0
@LBB1_26:
  vmovups yword ptr [rcx + r8], ymm0
  vmovups yword ptr [rcx + r8 + 32], ymm0
  vmovups yword ptr [rcx + r8 + 64], ymm0
  vmovups yword ptr [rcx + r8 + 96], ymm0
  sub r8, -128
  cmp rdx, r8
  jne @LBB1_26
  cmp r9d, eax
  je @LBB1_80
  test al, 28
  je @LBB1_32
@LBB1_29:
  mov rdx, r9
  mov r9d, eax
  and r9d, 2147483644
  vxorps xmm0, xmm0, xmm0
@LBB1_30:
  vmovups dqword ptr [rcx + 4*rdx], xmm0
  add rdx, 4
  cmp r9, rdx
  jne @LBB1_30
  cmp r9d, eax
  je @LBB1_80
@LBB1_32:
  mov dword ptr [rcx + 4*r9], 0
  inc r9
  cmp rax, r9
  jne @LBB1_32
  jmp @LBB1_80
@LBB1_33:
  mov eax, ebx
  and eax, 2147483616
  mov ecx, ebx
  shr ecx, 5
  and ecx, 67108863
  shl rcx, 7
  xor edx, edx
  vxorps xmm0, xmm0, xmm0
@LBB1_34:
  vmovups yword ptr [rdi + rdx], ymm0
  vmovups yword ptr [rdi + rdx + 32], ymm0
  vmovups yword ptr [rdi + rdx + 64], ymm0
  vmovups yword ptr [rdi + rdx + 96], ymm0
  sub rdx, -128
  cmp rcx, rdx
  jne @LBB1_34
  cmp eax, ebx
  je @LBB1_36
  test bl, 28
  je @LBB1_42
@LBB1_38:
  mov rcx, rax
  mov eax, ebx
  and eax, 2147483644
  vxorps xmm0, xmm0, xmm0
@LBB1_39:
  vmovups dqword ptr [rdi + 4*rcx], xmm0
  add rcx, 4
  cmp rax, rcx
  jne @LBB1_39
  cmp eax, ebx
  jne @LBB1_42
@LBB1_36:
  vmovss xmm6, dword ptr [rip + LCPI1_0]
  jmp @LBB1_44
@LBB1_42:
  vmovss xmm6, dword ptr [rip + LCPI1_0]
@LBB1_43:
  mov dword ptr [rdi + 4*rax], 0
  inc rax
  cmp rbx, rax
  jne @LBB1_43
@LBB1_44:
  mov r15, qword ptr [rsp + 272]
  vxorps xmm7, xmm7, xmm7
  xor esi, esi
@LBB1_45:
  vmovss xmm0, dword ptr [rdi + 4*rsi]
  vsubss xmm0, xmm0, xmm6
  vzeroupper
  call AMD64Exp
  vmovss dword ptr [rdi + 4*rsi], xmm0
  vaddss xmm7, xmm0, xmm7
  inc rsi
  cmp rbx, rsi
  jne @LBB1_45
  mov eax, dword ptr [rsp + 296]
  cmp eax, 3
  ja @LBB1_48
  xor eax, eax
  jmp @LBB1_57
@LBB1_48:
  cmp eax, 32
  jae @LBB1_50
  xor eax, eax
  jmp @LBB1_54
@LBB1_50:
  mov eax, ebx
  and eax, 2147483616
  vmovss xmm0, dword ptr [rip + LCPI1_3]
  vdivss xmm0, xmm0, xmm7
  vbroadcastss ymm0, xmm0
  xor ecx, ecx
@LBB1_51:
  vmulps ymm1, ymm0, yword ptr [rdi + 4*rcx]
  vmulps ymm2, ymm0, yword ptr [rdi + 4*rcx + 32]
  vmulps ymm3, ymm0, yword ptr [rdi + 4*rcx + 64]
  vmulps ymm4, ymm0, yword ptr [rdi + 4*rcx + 96]
  vmovups yword ptr [rdi + 4*rcx], ymm1
  vmovups yword ptr [rdi + 4*rcx + 32], ymm2
  vmovups yword ptr [rdi + 4*rcx + 64], ymm3
  vmovups yword ptr [rdi + 4*rcx + 96], ymm4
  add rcx, 32
  cmp rax, rcx
  jne @LBB1_51
  cmp eax, ebx
  je @LBB1_59
  test bl, 28
  je @LBB1_57
@LBB1_54:
  mov rcx, rax
  mov eax, ebx
  and eax, 2147483644
  vmovss xmm0, dword ptr [rip + LCPI1_3]
  vdivss xmm0, xmm0, xmm7
  vbroadcastss xmm0, xmm0
@LBB1_55:
  vmulps xmm1, xmm0, dqword ptr [rdi + 4*rcx]
  vmovups dqword ptr [rdi + 4*rcx], xmm1
  add rcx, 4
  cmp rax, rcx
  jne @LBB1_55
  cmp eax, ebx
  je @LBB1_59
@LBB1_57:
  vmovss xmm0, dword ptr [rip + LCPI1_3]
  vdivss xmm0, xmm0, xmm7
@LBB1_58:
  vmulss xmm1, xmm0, dword ptr [rdi + 4*rax]
  vmovss dword ptr [rdi + 4*rax], xmm1
  inc rax
  cmp rbx, rax
  jne @LBB1_58
@LBB1_59:
  test ebp, ebp
  jle @LBB1_80

  // Mix eight adjacent head channels at a time when a full cache row contains the head.
  test ebp, 7
  jnz @ValueColumns
  cmp ebx, 4
  jb @ValueColumns
  mov r14, qword ptr [rsp + 48]
  cmp r14d, ebp
  jl @ValueColumns
  shl r14, 2
  mov r13d, ebp
  shl r13, 2
  mov r10, qword ptr [rsp + 72]

  // The column path also permits an output view overlapping the scores or values.
  lea rdx, [r10 + r13]
  cmp rdx, r15
  jbe @ValueScores
  lea rax, [rbx - 1]
  imul rax, r14
  add rax, r15
  add rax, r13
  cmp r10, rax
  jb @ValueColumns

@ValueScores:
  lea rsi, [rdi + 4*rbx]
  cmp rdx, rdi
  jbe @ValueClear
  cmp r10, rsi
  jb @ValueColumns

@ValueClear:
  vxorps ymm0, ymm0, ymm0
  xor eax, eax
@ValueClearChannels:
  vmovups yword ptr [r10 + rax], ymm0
  add rax, 32
  cmp rax, r13
  jb @ValueClearChannels

  // Preserve the scalar prologue and the four-row addition order of the column kernel.
  mov ecx, ebx
  and ecx, 3
  jz @ValueQuad
@ValueRow:
  vbroadcastss ymm0, dword ptr [rdi]
  xor eax, eax
@ValueRowChannels:
  vmulps ymm4, ymm0, yword ptr [r15 + rax]
  vaddps ymm4, ymm4, yword ptr [r10 + rax]
  vmovups yword ptr [r10 + rax], ymm4
  add rax, 32
  cmp rax, r13
  jb @ValueRowChannels
  add rdi, 4
  add r15, r14
  dec ecx
  jnz @ValueRow

@ValueQuad:
  lea r9, [r15 + r14]
  lea r12, [r9 + r14]
  lea r11, [r12 + r14]
  vbroadcastss ymm0, dword ptr [rdi]
  vbroadcastss ymm1, dword ptr [rdi + 4]
  vbroadcastss ymm2, dword ptr [rdi + 8]
  vbroadcastss ymm3, dword ptr [rdi + 12]
  xor eax, eax
@ValueQuadChannels:
  vmulps ymm4, ymm0, yword ptr [r15 + rax]
  vaddps ymm4, ymm4, yword ptr [r10 + rax]
  vmulps ymm5, ymm1, yword ptr [r9 + rax]
  vmulps ymm6, ymm2, yword ptr [r12 + rax]
  vaddps ymm5, ymm6, ymm5
  vaddps ymm4, ymm5, ymm4
  vmulps ymm5, ymm3, yword ptr [r11 + rax]
  vaddps ymm4, ymm5, ymm4
  vmovups yword ptr [r10 + rax], ymm4
  add rax, 32
  cmp rax, r13
  jb @ValueQuadChannels
  lea r15, [r11 + r14]
  add rdi, 16
  cmp rdi, rsi
  jb @ValueQuad
  jmp @LBB1_80

@ValueColumns:
  mov eax, ebp
  mov qword ptr [rsp + 64], rax
  cmp dword ptr [rsp + 296], 4
  setae al
  mov rcx, qword ptr [rsp + 48]
  cmp ecx, 1
  sete dl
  and dl, al
  mov byte ptr [rsp + 47], dl
  mov edx, ebx
  and edx, 2147483616
  mov r14d, ebx
  and r14d, 2147483644
  mov eax, ebx
  and eax, 3
  mov qword ptr [rsp + 56], rax
  lea r10, [r15 + 96]
  lea rax, [4*rcx]
  shl rcx, 4
  mov qword ptr [rsp + 48], rcx
  xor r13d, r13d
  vxorps xmm0, xmm0, xmm0
  mov r9, qword ptr [rsp + 48]
  jmp @LBB1_62
@LBB1_61:
  mov rcx, qword ptr [rsp + 72]
  vmovss dword ptr [rcx + 4*r13], xmm1
  inc r13
  add r10, 4
  add r15, 4
  cmp r13, qword ptr [rsp + 64]
  je @LBB1_80
@LBB1_62:
  cmp byte ptr [rsp + 47], 0
  je @LBB1_65
  cmp dword ptr [rsp + 296], 32
  jae @LBB1_66
  vxorps xmm1, xmm1, xmm1
  xor ecx, ecx
  jmp @LBB1_70
@LBB1_65:
  vxorps xmm1, xmm1, xmm1
  xor r8d, r8d
  jmp @LBB1_73
@LBB1_66:
  vxorps xmm1, xmm1, xmm1
  xor r8d, r8d
  vxorps xmm2, xmm2, xmm2
  vxorps xmm3, xmm3, xmm3
  vxorps xmm4, xmm4, xmm4
@LBB1_67:
  vmovups ymm5, yword ptr [r10 + 4*r8 - 96]
  vmovups ymm6, yword ptr [r10 + 4*r8 - 64]
  vmovups ymm7, yword ptr [r10 + 4*r8 - 32]
  vmovups ymm8, yword ptr [r10 + 4*r8]
  vmulps ymm5, ymm5, yword ptr [rdi + 4*r8]
  vaddps ymm1, ymm5, ymm1
  vmulps ymm5, ymm6, yword ptr [rdi + 4*r8 + 32]
  vaddps ymm2, ymm5, ymm2
  vmulps ymm5, ymm7, yword ptr [rdi + 4*r8 + 64]
  vmulps ymm6, ymm8, yword ptr [rdi + 4*r8 + 96]
  vaddps ymm3, ymm5, ymm3
  vaddps ymm4, ymm6, ymm4
  add r8, 32
  cmp rdx, r8
  jne @LBB1_67
  vaddps ymm1, ymm2, ymm1
  vaddps ymm1, ymm3, ymm1
  vaddps ymm1, ymm4, ymm1
  vextractf128 xmm2, ymm1, 1
  vaddps xmm1, xmm1, xmm2
  vshufpd xmm2, xmm1, xmm1, 1
  vaddps xmm1, xmm1, xmm2
  vmovshdup xmm2, xmm1
  vaddss xmm1, xmm1, xmm2
  cmp edx, ebx
  je @LBB1_61
  mov rcx, rdx
  mov r8, rdx
  test bl, 28
  je @LBB1_73
@LBB1_70:
  vblendps xmm1, xmm0, xmm1, 1
@LBB1_71:
  vmovups xmm2, dqword ptr [r15 + 4*rcx]
  vmulps xmm2, xmm2, dqword ptr [rdi + 4*rcx]
  vaddps xmm1, xmm2, xmm1
  add rcx, 4
  cmp r14, rcx
  jne @LBB1_71
  vshufpd xmm2, xmm1, xmm1, 1
  vaddps xmm1, xmm1, xmm2
  vmovshdup xmm2, xmm1
  vaddss xmm1, xmm1, xmm2
  mov r8, r14
  cmp r14d, ebx
  je @LBB1_61
@LBB1_73:
  mov r11, qword ptr [rsp + 56]
  test r11, r11
  je @LBB1_77
  mov rcx, rax
  imul rcx, r8
  add rcx, r15
  mov rbp, r8
@LBB1_75:
  vmovss xmm2, dword ptr [rcx]
  vmulss xmm2, xmm2, dword ptr [rdi + 4*rbp]
  vaddss xmm1, xmm2, xmm1
  inc rbp
  add rcx, rax
  dec r11
  jne @LBB1_75
  sub r8, rbx
  cmp r8, -4
  ja @LBB1_61
  jmp @LBB1_78
@LBB1_77:
  mov rbp, r8
  sub r8, rbx
  cmp r8, -4
  ja @LBB1_61
@LBB1_78:
  lea r8, [rbp + 3]
  imul r8, rax
  lea rsi, [rbp + 2]
  imul rsi, rax
  mov r11, rax
  imul r11, rbp
  lea rcx, [rbp + 1]
  imul rcx, rax
  mov r12, r15
@LBB1_79:
  vmovss xmm2, dword ptr [r12 + r11]
  vmulss xmm2, xmm2, dword ptr [rdi + 4*rbp]
  vaddss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [r12 + rcx]
  vmulss xmm2, xmm2, dword ptr [rdi + 4*rbp + 4]
  vmovss xmm3, dword ptr [r12 + rsi]
  vmulss xmm3, xmm3, dword ptr [rdi + 4*rbp + 8]
  vaddss xmm2, xmm3, xmm2
  vaddss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [r12 + r8]
  vmulss xmm2, xmm2, dword ptr [rdi + 4*rbp + 12]
  vaddss xmm1, xmm2, xmm1
  add rbp, 4
  add r12, r9
  cmp rbx, rbp
  jne @LBB1_79
  jmp @LBB1_61
@LBB1_80:
  vmovaps xmm6, dqword ptr [rsp + 80]
  vmovaps xmm7, dqword ptr [rsp + 96]
  vmovaps xmm8, dqword ptr [rsp + 112]
  vmovaps xmm9, dqword ptr [rsp + 128]
  vmovaps xmm10, dqword ptr [rsp + 144]
  add rsp, 168
  pop rbx
  pop rbp
  pop rdi
  pop rsi
  pop r12
  pop r13
  pop r14
  pop r15
  vzeroupper
end;//*)
{$endif}

{$ifdef cpuamd64}
procedure AMD64DoGEGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3d372713);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_2:TPasLLMUInt32=TPasLLMUInt32($3f4c422a);
      LCPI0_3:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($41102cb3);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($40000000);
      LCPI0_6:TPasLLMUInt32=TPasLLMUInt32($4038aa3b);
      LCPI0_7:TPasLLMUInt32=TPasLLMUInt32($cb400000);
      LCPI0_8:TPasLLMUInt32=TPasLLMUInt32($bf317200);
      LCPI0_9:TPasLLMUInt32=TPasLLMUInt32($b5bfbe8e);
      LCPI0_10:TPasLLMUInt32=TPasLLMUInt32($3effffff);
      LCPI0_11:TPasLLMUInt32=TPasLLMUInt32($3e2aaa57);
      LCPI0_12:TPasLLMUInt32=TPasLLMUInt32($3d2aab9b);
      LCPI0_13:TPasLLMUInt32=TPasLLMUInt32($3c09143e);
      LCPI0_14:TPasLLMUInt32=TPasLLMUInt32($3ab5aad1);
      LCPI0_15:TPasLLMUInt32=TPasLLMUInt32($bf800000);
      LCPI0_16:TPasLLMUInt32=TPasLLMUInt32($80000000);
      LCPI0_17:TPasLLMUInt32=TPasLLMUInt32($3f000000);
      LCPI0_18:array[0..3] of TPasLLMUInt32=(1,2,3,4);
asm
{$ifndef fpc}
 .noframe
{$endif}
  push rsi
  sub rsp, 160
  vmovaps dqword ptr [rsp + 144], xmm15
  vmovaps dqword ptr [rsp + 128], xmm14
  vmovaps dqword ptr [rsp + 112], xmm13
  vmovaps dqword ptr [rsp + 96], xmm12
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  xor r10d, r10d
  cmp r9d, 8
  jl @LBB0_3
  mov eax, r9d
  xor r10d, r10d
  vpbroadcastd ymm1, dword ptr [rip + LCPI0_1]
  vbroadcastss ymm3, dword ptr [rip + LCPI0_3]
  vbroadcastss ymm7, dword ptr [rip + LCPI0_7]
  vbroadcastss ymm12, dword ptr [rip + LCPI0_12]
  vbroadcastss ymm10, dword ptr [rip + LCPI0_13]
  vbroadcastss ymm14, dword ptr [rip + LCPI0_14]
  vbroadcastss ymm15, dword ptr [rip + LCPI0_15]
  vbroadcastss ymm0, dword ptr [rip + LCPI0_16]
  vbroadcastss ymm2, dword ptr [rip + LCPI0_17]
@LBB0_2:
  mov r11, r10
  vmovups ymm4, yword ptr [rdx + 4*r10]
  vmulps ymm5, ymm4, ymm4
  vbroadcastss ymm6, dword ptr [rip + LCPI0_0]
  vmulps ymm6, ymm5, ymm6
  vbroadcastss ymm5, dword ptr [rip + LCPI0_2]
  vmulps ymm5, ymm4, ymm5
  vfmadd213ps ymm5, ymm6, ymm5
  vaddps ymm6, ymm5, ymm5
  vbroadcastss ymm8, dword ptr [rip + LCPI0_6]
  vfmsub213ps ymm8, ymm5, ymm7
  vaddps ymm8, ymm8, ymm7
  vbroadcastss ymm9, dword ptr [rip + LCPI0_8]
  vfmadd231ps ymm6, ymm8, ymm9
  vbroadcastss ymm9, dword ptr [rip + LCPI0_9]
  vfmadd231ps ymm6, ymm9, ymm8
  vmulps ymm9, ymm6, ymm6
  vbroadcastss ymm11, dword ptr [rip + LCPI0_11]
  vbroadcastss ymm13, dword ptr [rip + LCPI0_10]
  vfmadd213ps ymm11, ymm6, ymm13
  vmovaps ymm13, ymm10
  vfmadd213ps ymm13, ymm6, ymm12
  vfmadd213ps ymm13, ymm9, ymm11
  vmulps ymm11, ymm9, ymm9
  vfmadd231ps ymm13, ymm14, ymm11
  vcvttps2dq ymm8, ymm8
  vpslld ymm8, ymm8, 23
  vfmadd213ps ymm13, ymm9, ymm6
  vpaddd ymm6, ymm8, ymm1
  vaddps ymm8, ymm15, ymm6
  vfmadd231ps ymm8, ymm6, ymm13
  vbroadcastss ymm6, dword ptr [rip + LCPI0_5]
  vaddps ymm6, ymm8, ymm6
  vrcpps ymm9, ymm6
  vmulps ymm11, ymm8, ymm9
  vfmsub231ps ymm8, ymm11, ymm6
  vfnmadd213ps ymm8, ymm9, ymm11
  vandps ymm6, ymm5, ymm3
  vbroadcastss ymm9, dword ptr [rip + LCPI0_4]
  vcmpleps ymm6, ymm6, ymm9
  vandps ymm5, ymm5, ymm0
  vorps ymm5, ymm5, ymm1
  vblendvps ymm5, ymm5, ymm8, ymm6
  vmulps ymm4, ymm4, ymm2
  vmulps ymm4, ymm4, yword ptr [r8 + 4*r10]
  vfmadd213ps ymm4, ymm5, ymm4
  vmovups yword ptr [rcx + 4*r10], ymm4
  add r10, 8
  add r11, 15
  cmp r11, rax
  jb @LBB0_2
@LBB0_3:
  cmp r10d, r9d
  jge @LBB0_5
  vmovd xmm0, r10d
  vpbroadcastd xmm0, xmm0
  vpor xmm0, xmm0, dqword ptr [rip + LCPI0_18]
  vmovd xmm1, r9d
  mov eax, r10d
  or eax, 5
  xor r11d, r11d
  cmp eax, r9d
  mov eax, 0
  sbb eax, eax
  mov esi, r10d
  or esi, 6
  cmp esi, r9d
  sbb r11d, r11d
  vpbroadcastd xmm1, xmm1
  vpmaxud xmm1, xmm0, xmm1
  vpcmpeqd xmm0, xmm0, xmm1
  vpcmpeqd xmm1, xmm1, xmm1
  vpshufd xmm0, xmm0, 147
  vpxor xmm0, xmm0, xmm1
  vpermq ymm0, ymm0, 196
  mov r9d, -1
  vmovd xmm1, r9d
  vpblendd ymm0, ymm0, ymm1, 129
  vmovd xmm1, eax
  vpbroadcastd ymm1, xmm1
  vpblendd ymm0, ymm0, ymm1, 32
  vmovd xmm1, r11d
  vpbroadcastd ymm1, xmm1
  vpblendd ymm0, ymm0, ymm1, 64
  mov eax, r10d
  vmaskmovps ymm1, ymm0, yword ptr [rdx + 4*rax]
  vbroadcastss ymm2, dword ptr [rip + LCPI0_0]
  vmulps ymm3, ymm1, ymm1
  vmulps ymm4, ymm3, ymm2
  vpbroadcastd ymm2, dword ptr [rip + LCPI0_1]
  vbroadcastss ymm3, dword ptr [rip + LCPI0_2]
  vmulps ymm3, ymm1, ymm3
  vfmadd213ps ymm3, ymm4, ymm3
  vbroadcastss ymm5, dword ptr [rip + LCPI0_3]
  vbroadcastss ymm4, dword ptr [rip + LCPI0_4]
  vandps ymm5, ymm3, ymm5
  vaddps ymm7, ymm3, ymm3
  vbroadcastss ymm6, dword ptr [rip + LCPI0_5]
  vbroadcastss ymm8, dword ptr [rip + LCPI0_6]
  vbroadcastss ymm9, dword ptr [rip + LCPI0_7]
  vfmsub213ps ymm8, ymm3, ymm9
  vaddps ymm8, ymm8, ymm9
  vbroadcastss ymm9, dword ptr [rip + LCPI0_8]
  vcvttps2dq ymm10, ymm8
  vfmadd213ps ymm9, ymm8, ymm7
  vbroadcastss ymm7, dword ptr [rip + LCPI0_9]
  vfmadd213ps ymm7, ymm8, ymm9
  vmulps ymm8, ymm7, ymm7
  vbroadcastss ymm9, dword ptr [rip + LCPI0_10]
  vbroadcastss ymm11, dword ptr [rip + LCPI0_11]
  vbroadcastss ymm12, dword ptr [rip + LCPI0_12]
  vfmadd213ps ymm11, ymm7, ymm9
  vbroadcastss ymm9, dword ptr [rip + LCPI0_13]
  vfmadd213ps ymm9, ymm7, ymm12
  vmulps ymm12, ymm8, ymm8
  vfmadd213ps ymm9, ymm8, ymm11
  vbroadcastss ymm11, dword ptr [rip + LCPI0_14]
  vfmadd213ps ymm11, ymm12, ymm9
  vfmadd213ps ymm11, ymm8, ymm7
  vpslld ymm7, ymm10, 23
  vpaddd ymm7, ymm7, ymm2
  vbroadcastss ymm8, dword ptr [rip + LCPI0_15]
  vaddps ymm8, ymm8, ymm7
  vfmadd231ps ymm8, ymm7, ymm11
  vaddps ymm6, ymm8, ymm6
  vrcpps ymm7, ymm6
  vcmpleps ymm4, ymm5, ymm4
  vmulps ymm5, ymm8, ymm7
  vfmsub231ps ymm8, ymm5, ymm6
  vfnmadd213ps ymm8, ymm7, ymm5
  vbroadcastss ymm5, dword ptr [rip + LCPI0_16]
  vandps ymm3, ymm3, ymm5
  vorps ymm2, ymm3, ymm2
  vblendvps ymm2, ymm2, ymm8, ymm4
  vbroadcastss ymm3, dword ptr [rip + LCPI0_17]
  vmaskmovps ymm4, ymm0, yword ptr [r8 + 4*rax]
  vmulps ymm1, ymm1, ymm3
  vmulps ymm1, ymm1, ymm4
  vfmadd213ps ymm1, ymm2, ymm1
  vmaskmovps yword ptr [rcx + 4*rax], ymm0, ymm1
@LBB0_5:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  vmovaps xmm12, dqword ptr [rsp + 96]
  vmovaps xmm13, dqword ptr [rsp + 112]
  vmovaps xmm14, dqword ptr [rsp + 128]
  vmovaps xmm15, dqword ptr [rsp + 144]
  add rsp, 160
  pop rsi
  vzeroupper
end;
{$endif}

{$ifdef cpuamd64}
procedure AMD64DoSwiGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($bfb8aa3b);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($cb400000);
      LCPI0_2:TPasLLMUInt32=TPasLLMUInt32($3f317200);
      LCPI0_3:TPasLLMUInt32=TPasLLMUInt32($b5bfbe8e);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32(1065353216);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      LCPI0_6:TPasLLMUInt32=TPasLLMUInt32($42fc0000);
      LCPI0_7:TPasLLMUInt32=TPasLLMUInt32($3d2b9f17);
      LCPI0_8:TPasLLMUInt32=TPasLLMUInt32($3c072010);
      LCPI0_9:TPasLLMUInt32=TPasLLMUInt32($3efffedb);
      LCPI0_10:TPasLLMUInt32=TPasLLMUInt32($3e2aaf33);
      LCPI0_11:TPasLLMUInt32=TPasLLMUInt32($3f7ffff6);
      LCPI0_12:TPasLLMUInt32=TPasLLMUInt32(2181038080);
      LCPI0_13:TPasLLMUInt32=TPasLLMUInt32(2130706432);
      LCPI0_14:TPasLLMUInt32=TPasLLMUInt32($43400000);
      LCPI0_15:array[0..3] of TPasLLMUInt32=(5,6,0,0);
      LCPI0_16:array[0..3] of TPasLLMUInt32=(4,1,2,3);
      LCPI0_17:TPasLLMUInt32=TPasLLMUInt32($7f7fffff); // Largest finite single, the bound of 1+exp(-x)
asm
{$ifndef fpc}
 .noframe
{$endif}
  sub rsp, 168
  vmovaps dqword ptr [rsp + 144], xmm15
  vmovdqa dqword ptr [rsp + 128], xmm14
  vmovaps dqword ptr [rsp + 112], xmm13
  vmovaps dqword ptr [rsp + 96], xmm12
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  xor r11d, r11d
  cmp r9d, 8
  jl @LBB0_6
  mov eax, r9d
  vbroadcastss ymm1, dword ptr [rip + LCPI0_1]
  vpbroadcastd ymm4, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm5, dword ptr [rip + LCPI0_5]
  vbroadcastss ymm8, dword ptr [rip + LCPI0_8]
  vbroadcastss ymm7, dword ptr [rip + LCPI0_10]
  vbroadcastss ymm11, dword ptr [rip + LCPI0_11]
  vbroadcastss ymm12, dword ptr [rip + LCPI0_4]
  xor r10d, r10d
  jmp @LBB0_2
@LBB0_4:
  vxorps xmm9, xmm9, xmm9
  vcmpleps ymm0, ymm0, ymm9
  vbroadcastss ymm10, dword ptr [rip + LCPI0_12]
  vpbroadcastd ymm9, dword ptr [rip + LCPI0_13]
  vandps ymm0, ymm10, ymm0
  vpaddd ymm9, ymm9, ymm0
  vpsubd ymm0, ymm14, ymm0
  vbroadcastss ymm10, dword ptr [rip + LCPI0_14]
  vcmpleps ymm6, ymm6, ymm10
  vmulps ymm10, ymm9, ymm9
  vfmadd231ps ymm0, ymm3, ymm0
  vmulps ymm0, ymm9, ymm0
  vfmadd231ps ymm13, ymm3, ymm13
  vblendvps ymm0, ymm13, ymm0, ymm2
  vblendvps ymm13, ymm10, ymm0, ymm6
@LBB0_5:
  vaddps ymm0, ymm13, ymm12
  // 1+exp(-x) is infinite for gates below about -88, the refinement of the division would then give inf*0=NaN
  vbroadcastss ymm2, dword ptr [rip + LCPI0_17]
  vminps ymm0, ymm0, ymm2
  vrcpps ymm2, ymm0
  vmulps ymm3, ymm15, yword ptr [r8 + 4*r10]
  vmulps ymm6, ymm3, ymm2
  vfmsub213ps ymm0, ymm6, ymm3
  vfnmadd213ps ymm0, ymm2, ymm6
  vmovups yword ptr [rcx + 4*r10], ymm0
  lea r11, [r10 + 8]
  add r10, 15
  cmp r10, rax
  mov r10, r11
  jae @LBB0_6
@LBB0_2:
  vmovups ymm15, yword ptr [rdx + 4*r10]
  vbroadcastss ymm2, dword ptr [rip + LCPI0_0]
  vfmsub213ps ymm2, ymm15, ymm1
  vaddps ymm0, ymm2, ymm1
  vbroadcastss ymm3, dword ptr [rip + LCPI0_2]
  vfmadd213ps ymm3, ymm0, ymm15
  vbroadcastss ymm6, dword ptr [rip + LCPI0_3]
  vfmsub231ps ymm3, ymm0, ymm6
  vpslld ymm14, ymm2, 23
  vmulps ymm2, ymm3, ymm3
  vmovaps ymm6, ymm8
  vbroadcastss ymm9, dword ptr [rip + LCPI0_7]
  vfmadd213ps ymm6, ymm3, ymm9
  vmovaps ymm10, ymm7
  vbroadcastss ymm9, dword ptr [rip + LCPI0_9]
  vfmadd213ps ymm10, ymm3, ymm9
  vfmadd231ps ymm10, ymm2, ymm6
  vpaddd ymm13, ymm14, ymm4
  vmulps ymm3, ymm11, ymm3
  vfmadd231ps ymm3, ymm2, ymm10
  vandps ymm6, ymm0, ymm5
  vbroadcastss ymm2, dword ptr [rip + LCPI0_6]
  vcmpltps ymm2, ymm2, ymm6
  vtestps ymm2, ymm2
  jne @LBB0_4
  vfmadd213ps ymm13, ymm3, ymm13
  jmp @LBB0_5
@LBB0_6:
  cmp r11d, r9d
  jge @LBB0_11
  vmovd xmm0, r11d
  vpbroadcastd xmm0, xmm0
  vpor xmm1, xmm0, dqword ptr [rip + LCPI0_15]
  vmovd xmm2, r9d
  vpbroadcastd xmm2, xmm2
  vpor xmm0, xmm0, dqword ptr [rip + LCPI0_16]
  vpcmpgtd xmm0, xmm2, xmm0
  vpermq ymm0, ymm0, 196
  mov eax, -1
  vmovd xmm3, eax
  vpblendd ymm0, ymm0, ymm3, 129
  vpcmpgtd xmm1, xmm2, xmm1
  vpmovsxdq xmm1, xmm1
  vinserti128 ymm1, ymm0, xmm1, 1
  vpblendd ymm0, ymm0, ymm1, 96
  mov r9d, r11d
  vmaskmovps ymm1, ymm0, yword ptr [rdx + 4*r9]
  vbroadcastss ymm2, dword ptr [rip + LCPI0_0]
  vbroadcastss ymm3, dword ptr [rip + LCPI0_1]
  lea rax, [rcx + 4*r9]
  vfmsub213ps ymm2, ymm1, ymm3
  vbroadcastss ymm4, dword ptr [rip + LCPI0_2]
  vaddps ymm3, ymm2, ymm3
  vfmadd213ps ymm4, ymm3, ymm1
  vbroadcastss ymm6, dword ptr [rip + LCPI0_3]
  vfmsub213ps ymm6, ymm3, ymm4
  vpslld ymm4, ymm2, 23
  vpbroadcastd ymm2, dword ptr [rip + LCPI0_4]
  vpaddd ymm2, ymm4, ymm2
  vbroadcastss ymm5, dword ptr [rip + LCPI0_5]
  vandps ymm5, ymm3, ymm5
  vbroadcastss ymm7, dword ptr [rip + LCPI0_6]
  vbroadcastss ymm8, dword ptr [rip + LCPI0_7]
  vmulps ymm9, ymm6, ymm6
  vbroadcastss ymm10, dword ptr [rip + LCPI0_8]
  vfmadd213ps ymm10, ymm6, ymm8
  vbroadcastss ymm8, dword ptr [rip + LCPI0_9]
  vbroadcastss ymm11, dword ptr [rip + LCPI0_10]
  vfmadd213ps ymm11, ymm6, ymm8
  vfmadd231ps ymm11, ymm9, ymm10
  vbroadcastss ymm8, dword ptr [rip + LCPI0_11]
  vmulps ymm6, ymm8, ymm6
  vfmadd231ps ymm6, ymm9, ymm11
  vcmpltps ymm7, ymm7, ymm5
  vtestps ymm7, ymm7
  je @LBB0_8
  vxorps xmm8, xmm8, xmm8
  vcmpleps ymm3, ymm3, ymm8
  vbroadcastss ymm8, dword ptr [rip + LCPI0_12]
  vandps ymm3, ymm8, ymm3
  vpbroadcastd ymm8, dword ptr [rip + LCPI0_13]
  vpaddd ymm8, ymm8, ymm3
  vpsubd ymm3, ymm4, ymm3
  vbroadcastss ymm4, dword ptr [rip + LCPI0_14]
  vcmpleps ymm4, ymm5, ymm4
  vmulps ymm5, ymm8, ymm8
  vfmadd231ps ymm3, ymm6, ymm3
  vmulps ymm3, ymm8, ymm3
  vfmadd231ps ymm2, ymm6, ymm2
  vblendvps ymm2, ymm2, ymm3, ymm7
  vblendvps ymm2, ymm5, ymm2, ymm4
  jmp @LBB0_10
@LBB0_8:
  vfmadd213ps ymm2, ymm6, ymm2
@LBB0_10:
  vbroadcastss ymm3, dword ptr [rip + LCPI0_4]
  vaddps ymm2, ymm2, ymm3
  vbroadcastss ymm3, dword ptr [rip + LCPI0_17]
  vminps ymm2, ymm2, ymm3
  vrcpps ymm3, ymm2
  vmaskmovps ymm4, ymm0, yword ptr [r8 + 4*r9]
  vmulps ymm1, ymm4, ymm1
  vmulps ymm4, ymm1, ymm3
  vfmsub213ps ymm2, ymm4, ymm1
  vfnmadd213ps ymm2, ymm3, ymm4
  vmaskmovps yword ptr [rax], ymm0, ymm2
@LBB0_11:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  vmovaps xmm12, dqword ptr [rsp + 96]
  vmovaps xmm13, dqword ptr [rsp + 112]
  vmovaps xmm14, dqword ptr [rsp + 128]
  vmovaps xmm15, dqword ptr [rsp + 144]
  add rsp, 168
  vzeroupper
end;
{$endif}

end.
