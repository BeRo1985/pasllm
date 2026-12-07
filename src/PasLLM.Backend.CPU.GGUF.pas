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
unit PasLLM.Backend.CPU.GGUF;
{$i PasLLM.inc}

interface

uses PasLLM.Types;

type TPasLLMQ8KBlock=packed record
      Scale:TPasLLMFloat;
      Values:array[0..255] of TPasLLMInt8;
      Sums:array[0..15] of TPasLLMInt16;
     end;
     PPasLLMQ8KBlock=^TPasLLMQ8KBlock;
     TPasLLMQ8KBlocks=array of TPasLLMQ8KBlock;

function PasLLMQuantizeQ8K(const aInput:TPasLLMFloatDynamicArray;out aBlocks:TPasLLMQ8KBlocks):boolean;
function PasLLMDotQ4KQ8KPascal(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
function PasLLMDotQ4KQ8K(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
function PasLLMDotQ6KQ8KPascal(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
function PasLLMDotQ6KQ8K(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;

implementation

uses PasLLM.Tensor;

{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
function Q8KPeakIndexAVX2(const aInput:PPasLLMFloatArray):TPasLLMInt32;
                          assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const MagnitudeMask:TPasLLMUInt32=$7fffffff;
asm
 {$ifndef fpc}
 .noframe
 {$endif}

 // Compare magnitudes as integers so a NaN, even a signaling NaN, reaches the range check.
 vpbroadcastd ymm1,dword ptr [rip+MagnitudeMask]
 vpxor ymm0,ymm0,ymm0
 vpxor ymm4,ymm4,ymm4
 xor eax,eax
@Maximum:
 vpand ymm2,ymm1,[rcx+rax]
 vpand ymm3,ymm1,[rcx+rax+32]
 vpmaxud ymm0,ymm0,ymm2
 vpmaxud ymm4,ymm4,ymm3
 add eax,64
 cmp eax,1024
 jne @Maximum

 // Broadcast the maximum across the eight lanes.
 vpmaxud ymm0,ymm0,ymm4
 vextracti128 xmm2,ymm0,1
 vpmaxud xmm0,xmm0,xmm2
 vpshufd xmm2,xmm0,$4e
 vpmaxud xmm0,xmm0,xmm2
 vpshufd xmm2,xmm0,$b1
 vpmaxud xmm0,xmm0,xmm2
 vpbroadcastd ymm0,xmm0

 // The first tied sample supplies the sign, even when equal magnitudes have opposite signs.
 xor eax,eax
@FirstIndex:
 vpand ymm2,ymm1,[rcx+rax*4]
 vpcmpeqd ymm2,ymm2,ymm0
 vmovmskps edx,ymm2
 test edx,edx
 jnz @Found
 add eax,8
 jmp @FirstIndex
@Found:
 bsf edx,edx
 add eax,edx
 vzeroupper
end;

procedure QuantizeQ8KValuesAVX2(const aInput:PPasLLMFloatArray;const aBlock:PPasLLMQ8KBlock;const aInverseScale:TPasLLMFloat);
                                assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const ByteOnes:TPasLLMUInt32=$01010101;
      PackOrder:array[0..7] of TPasLLMUInt32=(0,4,1,5,2,6,3,7);
asm
 {$ifndef fpc}
 .noframe
 {$endif}

 vbroadcastss ymm4,xmm2
 vpbroadcastd ymm5,dword ptr [rip+ByteOnes]
 lea r8,[rdx+260]
 xor eax,eax
@Groups:
 // Scale in FP32, round to nearest and restore sample order after packing.
 vmulps ymm0,ymm4,[rcx+rax*4]
 vmulps ymm1,ymm4,[rcx+rax*4+32]
 vmulps ymm2,ymm4,[rcx+rax*4+64]
 vmulps ymm3,ymm4,[rcx+rax*4+96]
 vcvtps2dq ymm0,ymm0
 vcvtps2dq ymm1,ymm1
 vcvtps2dq ymm2,ymm2
 vcvtps2dq ymm3,ymm3
 vpackssdw ymm0,ymm0,ymm1
 vpackssdw ymm2,ymm2,ymm3
 vpacksswb ymm0,ymm0,ymm2
 vmovdqu ymm1,[rip+PackOrder]
 vpermd ymm0,ymm1,ymm0
 vmovdqu [rdx+rax+4],ymm0

 // Each 128-bit lane contains one group of 16 signed activation codes.
 vpmaddubsw ymm0,ymm5,ymm0
 vphaddw ymm0,ymm0,ymm0
 vphaddw ymm0,ymm0,ymm0
 vphaddw ymm0,ymm0,ymm0
 vextracti128 xmm1,ymm0,1
 vpunpcklwd xmm0,xmm0,xmm1
 vmovd dword ptr [r8],xmm0

 add r8,4
 add eax,32
 cmp eax,256
 jne @Groups
 vzeroupper
end;
{$ifend}

function PasLLMQuantizeQ8K(const aInput:TPasLLMFloatDynamicArray;out aBlocks:TPasLLMQ8KBlocks):boolean;
const MinimumPeakBits=$03000000; // 2^-121 leaves the reciprocal scale in FP32 range.
      MaximumPeakBits=$6d000000; // 2^91 leaves room to multiply a block sum by any finite FP16 factor.
var BlockIndex:TPasLLMSizeInt;
    Index,GroupIndex,PeakIndex,GroupSum,Code:TPasLLMInt32;
    Magnitude,PeakMagnitude:TPasLLMUInt32;
    Input:PPasLLMFloatArray;
    Block:PPasLLMQ8KBlock;
    InverseScale,Scaled:TPasLLMFloat;
{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
    UseAVX2:boolean;
{$ifend}
begin

 // K-quant rows have complete 256-element blocks.
 aBlocks:=nil;
 if (length(aInput)=0) or ((length(aInput) and 255)<>0) then begin
  result:=false;
  exit;
 end;
 SetLength(aBlocks,length(aInput) div 256);

 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 UseAVX2:=(PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0;
 {$ifend}

 for BlockIndex:=0 to length(aBlocks)-1 do begin

  // Keep the sign of the first largest magnitude, checking the bits before doing arithmetic.
  Input:=@aInput[BlockIndex*256];
  Block:=@aBlocks[BlockIndex];
  {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
  if UseAVX2 then begin
   PeakIndex:=Q8KPeakIndexAVX2(Input);
   PeakMagnitude:=PPasLLMUInt32Array(Input)^[PeakIndex] and $7fffffff;
  end else
  {$ifend}
  begin
   PeakMagnitude:=0;
   PeakIndex:=0;
   for Index:=0 to 255 do begin
    Magnitude:=PPasLLMUInt32Array(Input)^[Index] and $7fffffff;
    if Magnitude>PeakMagnitude then begin
     PeakMagnitude:=Magnitude;
     PeakIndex:=Index;
    end;
   end;
  end;

  // Clear a silent block. Leave extreme scales and non-finite inputs to the FP32 path.
  if PeakMagnitude=0 then begin
   FillChar(Block^,SizeOf(Block^),0);
   continue;
  end;
  if (PeakMagnitude<MinimumPeakBits) or (PeakMagnitude>MaximumPeakBits) then begin
   aBlocks:=nil;
   result:=false;
   exit;
  end;

  // Round each scaled value to the nearest integer and keep the signed sum of each group.
  InverseScale:=-127.0/Input^[PeakIndex];
  Block^.Scale:=1.0/InverseScale;
  {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
  if UseAVX2 then begin
   QuantizeQ8KValuesAVX2(Input,Block,InverseScale);
   continue;
  end;
  {$ifend}

  for GroupIndex:=0 to 15 do begin

   GroupSum:=0;
   for Index:=GroupIndex*16 to (GroupIndex*16)+15 do begin
    Scaled:=Input^[Index]*InverseScale;
    Code:=round(Scaled);
    Block^.Values[Index]:=TPasLLMInt8(Code);
    inc(GroupSum,Code);
   end;
   Block^.Sums[GroupIndex]:=GroupSum;

  end;

 end;

 result:=true;

end;

function PasLLMDotQ4KQ8KPascal(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
var BlockIndex:TPasLLMSizeInt;
    GroupIndex,Index,Scale,Minimum,Product,ScaledProducts,ScaledMinimums,Shift:TPasLLMInt32;
    Block:PPasLLMQ8KBlock;
    Weight,Quants:PPasLLMUInt8Array;
    Inputs:PPasLLMInt8Array;
    Factor,Offset,Contribution:TPasLLMFloat;
begin

 // The weight nibbles are interleaved by pairs of 32-value groups.
 result:=0.0;
 Weight:=aWeights;
 for BlockIndex:=0 to length(aBlocks)-1 do begin

  Block:=@aBlocks[BlockIndex];
  ScaledProducts:=0;
  ScaledMinimums:=0;
  for GroupIndex:=0 to 7 do begin

   // Unpack the six-bit group scale and minimum.
   if GroupIndex<4 then begin
    Scale:=Weight^[4+GroupIndex] and 63;
    Minimum:=Weight^[8+GroupIndex] and 63;
   end else begin
    Scale:=(Weight^[8+GroupIndex] and 15) or ((Weight^[GroupIndex] shr 6) shl 4);
    Minimum:=(Weight^[8+GroupIndex] shr 4) or ((Weight^[4+GroupIndex] shr 6) shl 4);
   end;

   // Apply the minimum once using the sums computed when quantizing the input.
   Quants:=@Weight^[16+((GroupIndex shr 1)*32)];
   Shift:=(GroupIndex and 1)*4;
   Inputs:=@Block^.Values[GroupIndex*32];
   Product:=0;
   for Index:=0 to 31 do begin
    inc(Product,((Quants^[Index] shr Shift) and 15)*Inputs^[Index]);
   end;
   inc(ScaledProducts,Product*Scale);
   inc(ScaledMinimums,(Block^.Sums[GroupIndex*2]+Block^.Sums[(GroupIndex*2)+1])*Minimum);

  end;

  // Both weighted integer sums are exact within a block.
  Factor:=ConvertFloat16ToFloat32(Weight^[0] or (TPasLLMUInt16(Weight^[1]) shl 8))*Block^.Scale;
  Offset:=ConvertFloat16ToFloat32(Weight^[2] or (TPasLLMUInt16(Weight^[3]) shl 8))*Block^.Scale;
  Contribution:=(Factor*ScaledProducts)-(Offset*ScaledMinimums);
  result:=result+Contribution;
  Weight:=@Weight^[144];

 end;

end;

{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
function DotQ4KQ8KAVX2(const aWeights:pointer;const aBlocks:PPasLLMQ8KBlock;const aCount:TPasLLMSizeInt):TPasLLMFloat;
                       assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const NibbleMask:TPasLLMUInt32=$0f0f0f0f;
      ScaleLow:array[0..3] of TPasLLMUInt32=($3f3f3f3f,$3f3f3f3f,0,0);
      ScaleHigh:array[0..3] of TPasLLMUInt32=($30303030,$30303030,0,0);
asm
 {$ifndef fpc}
 .noframe
 {$endif}

 // Use only volatile registers. Each vector holds 32 activations or 32 weight nibbles.
 vxorps xmm0,xmm0,xmm0
 vpbroadcastd ymm1,dword ptr [rip+NibbleMask]

@Block:
 xor r9d,r9d
@FourGroups:
 vmovdqu ymm2,[rcx+r9+16]
 vpsrlw ymm3,ymm2,4
 vpand ymm2,ymm2,ymm1
 vpand ymm3,ymm3,ymm1
 vpmaddubsw ymm2,ymm2,[rdx+r9*2+4]
 vpmaddubsw ymm3,ymm3,[rdx+r9*2+36]
 vphaddw ymm2,ymm2,ymm3

 vmovdqu ymm3,[rcx+r9+48]
 vpsrlw ymm4,ymm3,4
 vpand ymm3,ymm3,ymm1
 vpand ymm4,ymm4,ymm1
 vpmaddubsw ymm3,ymm3,[rdx+r9*2+68]
 vpmaddubsw ymm4,ymm4,[rdx+r9*2+100]
 vphaddw ymm3,ymm3,ymm4

 // Sixteen signed-byte by nibble products fit in each signed word.
 vphaddw ymm2,ymm2,ymm3
 vextracti128 xmm3,ymm2,1
 vpaddw xmm2,xmm2,xmm3
 test r9d,r9d
 jnz @Scales
 vmovdqa xmm5,xmm2
 mov r9d,64
 jmp @FourGroups

@Scales:
 vinserti128 ymm5,ymm5,xmm2,1

 // Reassemble the eight scales followed by the eight minima in one register.
 vmovq xmm2,qword ptr [rcx+4]
 vpsrld xmm3,xmm2,2
 vpand xmm2,xmm2,[rip+ScaleLow]
 vpand xmm3,xmm3,[rip+ScaleHigh]
 mov eax,[rcx+12]
 vmovd xmm4,eax
 shr eax,4
 vpinsrd xmm4,xmm4,eax,1
 vpand xmm4,xmm4,xmm1
 vpor xmm3,xmm3,xmm4
 vpunpckldq xmm2,xmm2,xmm3

 // Each group has two 16-value partial dots and two precomputed activation sums.
 vpunpcklbw xmm3,xmm2,xmm2
 vpmovzxbw ymm3,xmm3
 vpmaddwd ymm5,ymm5,ymm3
 vpunpckhbw xmm2,xmm2,xmm2
 vpmovzxbw ymm2,xmm2
 vpmaddwd ymm2,ymm2,[rdx+260]

 // Finish both integer sums before applying the FP16 factors and the activation scale.
 vphaddd ymm5,ymm5,ymm2
 vextracti128 xmm4,ymm5,1
 vpaddd xmm5,xmm5,xmm4
 vphaddd xmm5,xmm5,xmm5
 vcvtdq2ps xmm5,xmm5
 vmovd xmm3,dword ptr [rcx]
 vcvtph2ps xmm3,xmm3
 vbroadcastss xmm2,dword ptr [rdx]
 vmulps xmm3,xmm2,xmm3
 vmulps xmm5,xmm5,xmm3
 vhsubps xmm5,xmm5,xmm5
 vaddss xmm0,xmm0,xmm5

 add rcx,144
 add rdx,292
 dec r8
 jnz @Block
 vzeroupper
end;
{$ifend}

function PasLLMDotQ4KQ8K(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
const Features=PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask;
{$ifend}
begin

 if length(aBlocks)=0 then begin
  result:=0.0;
  exit;
 end;

 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 if (PasLLMCPUFeatures and Features)=Features then begin
  result:=DotQ4KQ8KAVX2(aWeights,@aBlocks[0],length(aBlocks));
  exit;
 end;
 {$ifend}

 result:=PasLLMDotQ4KQ8KPascal(aWeights,aBlocks);

end;

function PasLLMDotQ6KQ8KPascal(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
var BlockIndex:TPasLLMSizeInt;
    GroupIndex,Index,LowOffset,HighOffset,LowShift,HighShift,Code,Product,ScaledProducts:TPasLLMInt32;
    Block:PPasLLMQ8KBlock;
    Weight:PPasLLMUInt8Array;
    Inputs:PPasLLMInt8Array;
    Factor:TPasLLMFloat;
begin

 result:=0.0;
 Weight:=aWeights;
 for BlockIndex:=0 to length(aBlocks)-1 do begin

  // Each pair of 16-value groups shares the same shifts for both bit planes.
  Block:=@aBlocks[BlockIndex];
  ScaledProducts:=0;
  for GroupIndex:=0 to 15 do begin

   LowOffset:=((GroupIndex shr 3)*64)+((GroupIndex and 3)*16);
   HighOffset:=(128+((GroupIndex shr 3)*32))+((GroupIndex and 1)*16);
   LowShift:=GroupIndex and 4;
   HighShift:=GroupIndex and 6;
   Inputs:=@Block^.Values[GroupIndex*16];
   Product:=0;
   for Index:=0 to 15 do begin
    Code:=((Weight^[LowOffset+Index] shr LowShift) and 15) or
          (((Weight^[HighOffset+Index] shr HighShift) and 3) shl 4);
    inc(Product,(Code-32)*Inputs^[Index]);
   end;
   inc(ScaledProducts,Product*TPasLLMInt8(Weight^[192+GroupIndex]));

  end;

  // Apply the shared scales after the full integer sum.
  Factor:=ConvertFloat16ToFloat32(Weight^[208] or (TPasLLMUInt16(Weight^[209]) shl 8))*Block^.Scale;
  result:=result+(Factor*ScaledProducts);
  Weight:=@Weight^[210];

 end;

end;

{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
function DotQ6KQ8KAVX2(const aWeights:pointer;const aBlocks:PPasLLMQ8KBlock;const aCount:TPasLLMSizeInt):TPasLLMFloat;
                       assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const NibbleMask:array[0..3] of TPasLLMUInt64=($0f0f0f0f0f0f0f0f,$0f0f0f0f0f0f0f0f,$0f0f0f0f0f0f0f0f,$0f0f0f0f0f0f0f0f);
      HighMask:array[0..3] of TPasLLMUInt64=($3030303030303030,$3030303030303030,$3030303030303030,$3030303030303030);
      Ones:array[0..3] of TPasLLMUInt64=($0001000100010001,$0001000100010001,$0001000100010001,$0001000100010001);
      GroupOrder:array[0..7] of TPasLLMInt32=(0,4,1,5,2,6,3,7);
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vxorps xmm0,xmm0,xmm0

@Block:
 xor r9d,r9d
@Half:
 // Reconstruct the unsigned codes for each of the four 32-value slices.
 vmovdqu ymm4,[rcx+r9+128]
 vmovdqu ymm1,[rcx+r9*2]
 vpand ymm1,ymm1,[rip+NibbleMask]
 vpsllw ymm2,ymm4,4
 vpand ymm2,ymm2,[rip+HighMask]
 vpor ymm1,ymm1,ymm2
 vpmaddubsw ymm1,ymm1,[rdx+r9*4+4]
 vpmaddwd ymm1,ymm1,[rip+Ones]

 vmovdqu ymm2,[rcx+r9*2+32]
 vpand ymm2,ymm2,[rip+NibbleMask]
 vpsllw ymm3,ymm4,2
 vpand ymm3,ymm3,[rip+HighMask]
 vpor ymm2,ymm2,ymm3
 vpmaddubsw ymm2,ymm2,[rdx+r9*4+36]
 vpmaddwd ymm2,ymm2,[rip+Ones]
 vphaddd ymm1,ymm1,ymm2

 vmovdqu ymm2,[rcx+r9*2]
 vpsrlw ymm2,ymm2,4
 vpand ymm2,ymm2,[rip+NibbleMask]
 vpand ymm3,ymm4,[rip+HighMask]
 vpor ymm2,ymm2,ymm3
 vpmaddubsw ymm2,ymm2,[rdx+r9*4+68]
 vpmaddwd ymm2,ymm2,[rip+Ones]

 vmovdqu ymm3,[rcx+r9*2+32]
 vpsrlw ymm3,ymm3,4
 vpand ymm3,ymm3,[rip+NibbleMask]
 vpsrlw ymm4,ymm4,2
 vpand ymm4,ymm4,[rip+HighMask]
 vpor ymm3,ymm3,ymm4
 vpmaddubsw ymm3,ymm3,[rdx+r9*4+100]
 vpmaddwd ymm3,ymm3,[rip+Ones]
 vphaddd ymm2,ymm2,ymm3

 // Restore group order, subtract the zero point and apply each signed scale in 32 bits.
 vphaddd ymm1,ymm1,ymm2
 vmovdqu ymm2,[rip+GroupOrder]
 vpermd ymm1,ymm2,ymm1
 mov eax,r9d
 shr eax,2
 vpmovsxwd ymm2,dqword ptr [rdx+rax*2+260]
 vpslld ymm2,ymm2,5
 vpsubd ymm1,ymm1,ymm2
 vpmovsxbd ymm2,qword ptr [rcx+rax+192]
 vpmulld ymm1,ymm1,ymm2
 test r9d,r9d
 jnz @Commit
 vmovdqa ymm5,ymm1
 mov r9d,32
 jmp @Half

@Commit:
 // Apply the two FP factors once per superblock.
 vpaddd ymm1,ymm1,ymm5
 vextracti128 xmm2,ymm1,1
 vpaddd xmm1,xmm1,xmm2
 vphaddd xmm1,xmm1,xmm1
 vphaddd xmm1,xmm1,xmm1
 vcvtdq2ps xmm1,xmm1
 movzx eax,word ptr [rcx+208]
 vmovd xmm2,eax
 vcvtph2ps xmm2,xmm2
 vmulss xmm2,xmm2,[rdx]
 vmulss xmm1,xmm1,xmm2
 vaddss xmm0,xmm0,xmm1

 add rcx,210
 add rdx,292
 dec r8
 jnz @Block
 vzeroupper
end;
{$ifend}

function PasLLMDotQ6KQ8K(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
const Features=PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask;
{$ifend}
begin

 if length(aBlocks)=0 then begin
  result:=0.0;
  exit;
 end;

 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 if (PasLLMCPUFeatures and Features)=Features then begin
  result:=DotQ6KQ8KAVX2(aWeights,@aBlocks[0],length(aBlocks));
  exit;
 end;
 {$ifend}

 result:=PasLLMDotQ6KQ8KPascal(aWeights,aBlocks);

end;

end.
