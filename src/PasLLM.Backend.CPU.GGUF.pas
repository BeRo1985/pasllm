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

uses PasLLM.Types,PasLLM.Loader.GGUF;

type TPasLLMQ8KBlock=packed record
      Scale:TPasLLMFloat;
      Values:array[0..255] of TPasLLMInt8;
      Sums:array[0..15] of TPasLLMInt16;
     end;
     PPasLLMQ8KBlock=^TPasLLMQ8KBlock;
     TPasLLMQ8KBlocks=array of TPasLLMQ8KBlock;

     // One activation row per position. An empty row selects the float fallback.
     TPasLLMQ8KRows=array of TPasLLMQ8KBlocks;

// Adjacent packed weight rows share one activation tile. The output is contiguous by position within each row.
procedure PasLLMDotGroupedQ8K(const aEncoding:TPasLLMGGMLType;const aWeights:pointer;const aWidth:TPasLLMInt32;
                             const aRows:TPasLLMQ8KRows;const aSums:PPasLLMFloatArray;const aSIMD:boolean;
                             const aCount:TPasLLMInt32=1);

function PasLLMQuantizeQ8K(const aInput:TPasLLMFloatDynamicArray;out aBlocks:TPasLLMQ8KBlocks):boolean;
function PasLLMQuantizeQ8KRow(const aInput:PPasLLMFloatArray;const aWidth:TPasLLMSizeInt;
                             out aBlocks:TPasLLMQ8KBlocks):boolean;
function PasLLMDotQ4KQ8KPascal(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
function PasLLMDotQ4KQ8K(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
function PasLLMDotQ6KQ8KPascal(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;
function PasLLMDotQ6KQ8K(const aWeights:pointer;const aBlocks:TPasLLMQ8KBlocks):TPasLLMFloat;

implementation

uses SysUtils,PasLLM.Tensor,PasLLM.Loader.GGUF.IQ;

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
begin
 result:=PasLLMQuantizeQ8KRow(pointer(aInput),length(aInput),aBlocks);
end;

// Each prompt position can be quantized directly from its slice of the input matrix.
function PasLLMQuantizeQ8KRow(const aInput:PPasLLMFloatArray;const aWidth:TPasLLMSizeInt;
                             out aBlocks:TPasLLMQ8KBlocks):boolean;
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
 if (not assigned(aInput)) or (aWidth<=0) or ((aWidth and 255)<>0) then begin
  result:=false;
  exit;
 end;
 SetLength(aBlocks,aWidth div 256);

 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 UseAVX2:=(PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0;
 {$ifend}

 for BlockIndex:=0 to length(aBlocks)-1 do begin

  // Keep the sign of the first largest magnitude, checking the bits before doing arithmetic.
  Input:=@aInput^[BlockIndex*256];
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

// A weight tile has one factor per sixteen signed levels. Q5_K also subtracts a multiple of the input sums.
const PasLLMWeightGroupCount=16;
type TPasLLMGroupedLevels=array[0..(16*PasLLMWeightGroupCount)-1] of TPasLLMInt8;
     TPasLLMGroupedScales=array[0..PasLLMWeightGroupCount-1] of TPasLLMFloat;
     TPasLLMGroupedMinima=array[0..PasLLMWeightGroupCount-1] of TPasLLMInt16;
     TPasLLMGroupedWeights=record
      Values:TPasLLMGroupedLevels;
      Scales:TPasLLMGroupedScales;
      Minima:TPasLLMGroupedMinima;
      Offset:TPasLLMFloat;
     end;
     PPasLLMGroupedWeights=^TPasLLMGroupedWeights;

// Accumulation in integers within each group keeps the full range of the signed byte products.
function GroupedDotPascal(const aTile:PPasLLMGroupedWeights;const aInput:PPasLLMQ8KBlock):TPasLLMFloat;
var Group,Index,Product,Minimum:TPasLLMInt32;
begin
 result:=0.0;
 Minimum:=0;
 for Group:=0 to 15 do begin
  Product:=0;
  for Index:=Group*16 to (Group*16)+15 do begin
   inc(Product,aTile^.Values[Index]*aInput^.Values[Index]);
  end;
  result:=result+(aTile^.Scales[Group]*Product);
  inc(Minimum,aTile^.Minima[Group]*aInput^.Sums[Group]);
 end;
 result:=(result-(aTile^.Offset*Minimum))*aInput^.Scale;
end;

{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
// Each lane reduces sixteen byte products. Moving the sign to the activation permits weights of -128
// since activation magnitudes never exceed 127. Two products fit in a word even at both limits.
function GroupedDotAVX2(const aTile:PPasLLMGroupedWeights;const aInput:PPasLLMQ8KBlock):TPasLLMFloat;
                        assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
type TPasLLMGroupOrder=array[0..7] of TPasLLMUInt32;
const Order:TPasLLMGroupOrder=(0,4,1,5,2,6,3,7);
asm
 {$ifndef fpc}
 .noframe
 {$endif}

 vpcmpeqw ymm5,ymm5,ymm5
 vpsrlw ymm5,ymm5,15
 vxorps xmm0,xmm0,xmm0
 xor r8d,r8d

@Half:
 vmovdqu ymm1,[rcx+r8+0]
 vmovdqu ymm2,[rdx+r8+4]
 vpsignb ymm2,ymm2,ymm1
 vpabsb ymm1,ymm1
 vpmaddubsw ymm1,ymm1,ymm2
 vpmaddwd ymm1,ymm1,ymm5

 vmovdqu ymm2,[rcx+r8+32]
 vmovdqu ymm3,[rdx+r8+36]
 vpsignb ymm3,ymm3,ymm2
 vpabsb ymm2,ymm2
 vpmaddubsw ymm2,ymm2,ymm3
 vpmaddwd ymm2,ymm2,ymm5

 vphaddd ymm1,ymm1,ymm2

 vmovdqu ymm3,[rcx+r8+64]
 vmovdqu ymm4,[rdx+r8+68]
 vpsignb ymm4,ymm4,ymm3
 vpabsb ymm3,ymm3
 vpmaddubsw ymm3,ymm3,ymm4
 vpmaddwd ymm3,ymm3,ymm5

 vmovdqu ymm4,[rcx+r8+96]
 vmovdqu ymm2,[rdx+r8+100]
 vpsignb ymm2,ymm2,ymm4
 vpabsb ymm4,ymm4
 vpmaddubsw ymm4,ymm4,ymm2
 vpmaddwd ymm4,ymm4,ymm5

 // The upper halves contain the odd groups after the two lane-local reductions.
 vphaddd ymm3,ymm3,ymm4
 vphaddd ymm1,ymm1,ymm3
 vmovdqu ymm2,[rip+Order]
 vpermd ymm1,ymm2,ymm1
 vcvtdq2ps ymm1,ymm1
 mov eax,r8d
 shr eax,2
 vmulps ymm1,ymm1,[rcx+rax+256]
 vaddps ymm0,ymm0,ymm1
 add r8d,128
 cmp r8d,256
 jne @Half

 // Minimum correction and the shared activation scale.
 vmovdqu ymm1,[rcx+320]
 vpmaddwd ymm1,ymm1,[rdx+260]
 vextracti128 xmm2,ymm1,1
 vpaddd xmm1,xmm1,xmm2
 vphaddd xmm1,xmm1,xmm1
 vphaddd xmm1,xmm1,xmm1
 vcvtdq2ps xmm1,xmm1
 vmulss xmm1,xmm1,[rcx+352]
 vextractf128 xmm2,ymm0,1
 vaddps xmm0,xmm0,xmm2
 vhaddps xmm0,xmm0,xmm0
 vhaddps xmm0,xmm0,xmm0
 vsubss xmm0,xmm0,xmm1
 vmulss xmm0,xmm0,[rdx]
 vzeroupper
end;

// Each bit of the high plane belongs to a different group of 32 consecutive weights.
procedure ExpandQ5AVX2(const aSource:PPasLLMUInt8Array;const aTile:PPasLLMGroupedWeights);
                       assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const Nibbles:TPasLLMUInt32=$0f0f0f0f;
      Fifth:TPasLLMUInt32=$10101010;
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vpbroadcastd ymm0,dword ptr [rip+Nibbles]
 vpbroadcastd ymm1,dword ptr [rip+Fifth]
 vmovdqu ymm2,[rcx+16]
 xor eax,eax
@Pair:
 vmovdqu ymm3,[rcx+rax+48]
 vpsrlw ymm4,ymm3,4
 vpand ymm3,ymm3,ymm0
 vpand ymm4,ymm4,ymm0
 vpsllw ymm5,ymm2,4
 vpand ymm5,ymm5,ymm1
 vpor ymm3,ymm3,ymm5
 vpsllw ymm5,ymm2,3
 vpand ymm5,ymm5,ymm1
 vpor ymm4,ymm4,ymm5
 vmovdqu [rdx+rax*2],ymm3
 vmovdqu [rdx+rax*2+32],ymm4
 vpsrlw ymm2,ymm2,2
 add eax,32
 cmp eax,128
 jne @Pair
 vzeroupper
end;

// The two shuffle lanes decode the low and high nibbles of one group independently.
procedure ExpandLevelsAVX2(const aSource:pointer;const aOutput:pointer;const aLevels:pointer;
                           const aStride:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const Nibbles:TPasLLMUInt32=$0f0f0f0f;
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vpbroadcastd ymm0,dword ptr [rip+Nibbles]
 vbroadcasti128 ymm1,[r8]
 mov eax,8
@Group:
 vmovdqu xmm2,[rcx]
 vpsrlw xmm3,xmm2,4
 vinserti128 ymm2,ymm2,xmm3,1
 vpand ymm2,ymm2,ymm0
 vpshufb ymm2,ymm1,ymm2
 vmovdqu [rdx],ymm2
 add rcx,r9
 add rdx,32
 dec eax
 jnz @Group
 vzeroupper
end;

// Each NVFP4 scale covers only eight packed bytes, with two such groups per shuffle lane.
procedure ExpandNVAVX2(const aSource:pointer;const aOutput:pointer;const aLevels:pointer);
                       assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const Nibbles:TPasLLMUInt32=$0f0f0f0f;
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vpbroadcastd ymm0,dword ptr [rip+Nibbles]
 vbroadcasti128 ymm1,[r8]
 mov eax,4
@Group:
 vmovdqu ymm2,[rcx+4]
 vpsrlw ymm3,ymm2,4
 vpand ymm2,ymm2,ymm0
 vpand ymm3,ymm3,ymm0
 vpshufb ymm2,ymm1,ymm2
 vpshufb ymm3,ymm1,ymm3
 vpunpcklqdq ymm4,ymm2,ymm3
 vpunpckhqdq ymm5,ymm2,ymm3
 vperm2i128 ymm2,ymm4,ymm5,$20
 vperm2i128 ymm3,ymm4,ymm5,$31
 vmovdqu [rdx],ymm2
 vmovdqu [rdx+32],ymm3
 add rcx,36
 add rdx,64
 dec eax
 jnz @Group
 vzeroupper
end;
{$ifend}

{$if defined(cpuaarch64) and defined(fpc)}
// The two half products fit in signed words. Pairwise widening precedes any further addition.
function GroupedDotNEON(const aTile:PPasLLMGroupedWeights;const aInput:PPasLLMQ8KBlock):TPasLLMFloat;
                        assembler; nostackframe;
asm
 add x2,x0,#256
 add x3,x1,#4
 mov w4,#16
 movi v0.4s,#0
.LGroup:
 ld1 {v1.16b},[x0],#16
 ld1 {v2.16b},[x3],#16
 .long 0x0e22c023 // smull v3.8h,v1.8b,v2.8b
 .long 0x4e228023 // smlal2 v3.8h,v1.16b,v2.16b
 .long 0x4e602863 // saddlp v3.4s,v3.8h
 addv s3,v3.4s
 scvtf s3,s3
 ldr s4,[x2],#4
 fmul s3,s3,s4
 fadd s0,s0,s3
 subs w4,w4,#1
 b.ne .LGroup

 // Products of the group minima and the quantizer's input sums.
 ld1 {v1.8h,v2.8h},[x2],#32
 ld1 {v3.8h,v4.8h},[x3]
 .long 0x0e63c025 // smull v5.4s,v1.4h,v3.4h
 .long 0x4e638025 // smlal2 v5.4s,v1.8h,v3.8h
 .long 0x0e648045 // smlal v5.4s,v2.4h,v4.4h
 .long 0x4e648045 // smlal2 v5.4s,v2.8h,v4.8h
 addv s5,v5.4s
 scvtf s5,s5
 ldr s1,[x2]
 fmul s5,s5,s1
 fsub s0,s0,s5
 ldr s1,[x1]
 fmul s0,s0,s1
end;
{$ifend}

// Byte loads also work on checkpoints with unaligned half precision factors.
function GroupHalf(const aData:PPasLLMUInt8Array;const aIndex:TPasLLMInt32):TPasLLMFloat; inline;
begin
 result:=ConvertFloat16ToFloat32(aData^[aIndex] or (TPasLLMUInt16(aData^[aIndex+1]) shl 8));
end;

// The fifth bit for group g is bit g of the 32 bytes preceding the low planes.
procedure ExpandGroupedQ5(const aData:PPasLLMUInt8Array;const aTile:PPasLLMGroupedWeights;const aAVX2:boolean);
var Scale,Minimum,Group,Index,Shift:TPasLLMInt32;
    Factor:TPasLLMFloat;
    LowBits,HighBits:PPasLLMUInt8Array;
begin

 // The group scale and minimum each use six bits.
 Factor:=GroupHalf(aData,0);
 aTile^.Offset:=GroupHalf(aData,2);
 for Group:=0 to 7 do begin
  if Group<4 then begin
   Scale:=aData^[4+Group] and 63;
   Minimum:=aData^[8+Group] and 63;
  end else begin
   Scale:=(aData^[8+Group] and 15) or ((aData^[Group] shr 6) shl 4);
   Minimum:=(aData^[8+Group] shr 4) or ((aData^[4+Group] shr 6) shl 4);
  end;
  aTile^.Scales[Group*2]:=Factor*Scale;
  aTile^.Scales[(Group*2)+1]:=Factor*Scale;
  aTile^.Minima[Group*2]:=Minimum;
  aTile^.Minima[(Group*2)+1]:=Minimum;
 end;

 // Both paths produce positive five-bit levels in column order.
 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 if aAVX2 then begin
  ExpandQ5AVX2(aData,aTile);
  exit;
 end;
 {$ifend}
 HighBits:=@aData^[16];
 for Group:=0 to 7 do begin
  LowBits:=@aData^[48+((Group shr 1)*32)];
  Shift:=(Group and 1)*4;
  for Index:=0 to 31 do begin
   aTile^.Values[(Group*32)+Index]:=((LowBits^[Index] shr Shift) and 15) or
                                    (((HighBits^[Index] shr Group) and 1) shl 4);
  end;
 end;

end;

// The scalar lookup splits each group into two equal halves.
procedure ExpandLevelGroup(const aData:PPasLLMUInt8Array;const aTarget,aLevels:PPasLLMInt8Array;
                           const aHalf:TPasLLMInt32);
var Index,Code:TPasLLMInt32;
begin
 for Index:=0 to aHalf-1 do begin
  Code:=aData^[Index];
  aTarget^[Index]:=aLevels^[Code and 15];
  aTarget^[aHalf+Index]:=aLevels^[Code shr 4];
 end;
end;

// FP4 levels are doubled so all products are integral. The factor of one half belongs to the group scale.
procedure ExpandGroupedWeights(const aEncoding:TPasLLMGGMLType;const aData:PPasLLMUInt8Array;
                               const aTile:PPasLLMGroupedWeights;const aAVX2:boolean);
type TPasLLMFP4Levels=array[0..15] of TPasLLMInt8;
const FP4Levels:TPasLLMFP4Levels=(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
var Group,HighBits,Selector,Stride,Start:TPasLLMInt32;
    Scale,Factor:TPasLLMFloat;
    Levels:PPasLLMInt8Array;
begin

 // Only Q5_K has a minimum correction.
 case aEncoding of
  TPasLLMGGMLType.Q5_K:begin
   ExpandGroupedQ5(aData,aTile,aAVX2);
  end;
  TPasLLMGGMLType.Q8_0:begin
   for Group:=0 to 7 do begin
    Scale:=GroupHalf(aData,Group*34);
    aTile^.Scales[Group*2]:=Scale;
    aTile^.Scales[(Group*2)+1]:=Scale;
    Move(aData^[(Group*34)+2],aTile^.Values[Group*32],32);
   end;
  end;
  TPasLLMGGMLType.IQ4_XS,TPasLLMGGMLType.MXFP4:begin

   // IQ4_XS shares a base factor across eight groups. MXFP4 prefixes each group with its exponent.
   if aEncoding=TPasLLMGGMLType.IQ4_XS then begin
    Levels:=PasLLMIQ4Levels;
    Start:=8;
    Stride:=16;
    Factor:=GroupHalf(aData,0);
    HighBits:=aData^[2] or (TPasLLMInt32(aData^[3]) shl 8);
    for Group:=0 to 7 do begin
     Selector:=(aData^[4+(Group shr 1)] shr ((Group and 1)*4)) and 15;
     Selector:=(Selector or (((HighBits shr (2*Group)) and 3) shl 4))-32;
     Scale:=Factor*Selector;
     aTile^.Scales[Group*2]:=Scale;
     aTile^.Scales[(Group*2)+1]:=Scale;
    end;
   end else begin
    Levels:=@FP4Levels;
    Start:=1;
    Stride:=17;
    for Group:=0 to 7 do begin
     Scale:=PasLLMScaleE8M0(aData^[Group*17])*0.5;
     aTile^.Scales[Group*2]:=Scale;
     aTile^.Scales[(Group*2)+1]:=Scale;
    end;
   end;

   // Both encodings place the high nibbles sixteen columns after the low ones.
   {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
   if aAVX2 then begin
    ExpandLevelsAVX2(@aData^[Start],@aTile^.Values,Levels,Stride);
    exit;
   end;
   {$ifend}
   for Group:=0 to 7 do begin
    ExpandLevelGroup(@aData^[Start+(Group*Stride)],@aTile^.Values[Group*32],Levels,16);
   end;

  end;
  TPasLLMGGMLType.NVFP4:begin

   // Four unsigned E4M3 scales precede four groups of sixteen values.
   for Group:=0 to 15 do begin
    aTile^.Scales[Group]:=PasLLMScaleE4M3(aData^[((Group shr 2)*36)+(Group and 3)])*0.5;
   end;

   {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
   if aAVX2 then begin
    ExpandNVAVX2(aData,@aTile^.Values,@FP4Levels);
    exit;
   end;
   {$ifend}
   for Group:=0 to 15 do begin
    Start:=(((Group shr 2)*36)+4)+((Group and 3)*8);
    ExpandLevelGroup(@aData^[Start],@aTile^.Values[Group*16],@FP4Levels,8);
   end;

  end;
  else begin
  end;
 end;

end;

// Each tile is expanded once for all positions before the next tile is read.
procedure PasLLMDotGroupedQ8K(const aEncoding:TPasLLMGGMLType;const aWeights:pointer;const aWidth:TPasLLMInt32;
                             const aRows:TPasLLMQ8KRows;const aSums:PPasLLMFloatArray;const aSIMD:boolean;
                             const aCount:TPasLLMInt32);
type TPasLLMGroupedTail=array[0..271] of TPasLLMUInt8;
var Tile:TPasLLMGroupedWeights;
    Tail:TPasLLMGroupedTail;
    Data,Source:PPasLLMUInt8Array;
    Sums:PPasLLMFloatArray;
    Row,Stride:TPasLLMSizeInt;
    BlockIndex,Position,Bytes,Elements,Remaining:TPasLLMInt32;
    Block:PPasLLMQ8KBlock;
    Product:TPasLLMFloat;
    UseAVX2:boolean;
begin

 // Selection is independent of the number of active rows in a mixed projection.
 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 UseAVX2:=aSIMD and ((PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0);
 {$else}
 UseAVX2:=false;
 {$ifend}

 // A short final tile contains only whole weight blocks. The corresponding activation row ends in zeros.
 if not (aEncoding in [TPasLLMGGMLType.Q5_K,TPasLLMGGMLType.Q8_0,TPasLLMGGMLType.IQ4_XS,
                       TPasLLMGGMLType.MXFP4,TPasLLMGGMLType.NVFP4]) then begin
  raise EArgumentException.Create('Unsupported grouped weight encoding');
 end;
 Elements:=TPasLLMGGUF.GGMLTypeBlockSize(aEncoding);
 if (aWidth<=0) or ((aWidth mod Elements)<>0) then begin
  raise EArgumentException.Create('Invalid grouped weight width');
 end;
 for Position:=0 to length(aRows)-1 do begin
  if assigned(aRows[Position]) and (length(aRows[Position])<>(((aWidth-1) div 256)+1)) then begin
   raise EArgumentException.Create('Invalid activation block count');
  end;
 end;
 if (length(aRows)=0) or (aCount<=0) then begin
  exit;
 end;

 // The complete tiles and the padded last tile have the same in-memory layout.
 Bytes:=(256 div Elements)*TPasLLMGGUF.GGMLTypeSize(aEncoding);
 FillChar(Tile.Minima,SizeOf(Tile.Minima),0);
 Tile.Offset:=0.0;
 FillChar(aSums^[0],(length(aRows)*aCount)*SizeOf(TPasLLMFloat),0);
 Stride:=(TPasLLMSizeInt(aWidth) div Elements)*TPasLLMGGUF.GGMLTypeSize(aEncoding);
 Source:=aWeights;
 Remaining:=aWidth;
 BlockIndex:=0;
 while Remaining>0 do begin

  // The activation panel stays hot while adjacent output rows consume its 256 columns.
  for Row:=0 to aCount-1 do begin

   // No load crosses the last packed weight row.
   Data:=@Source^[Row*Stride];
   if Remaining<256 then begin
    FillChar(Tail,SizeOf(Tail),0);
    Move(Data^[0],Tail[0],(Remaining div Elements)*TPasLLMGGUF.GGMLTypeSize(aEncoding));
    Data:=@Tail;
   end;
   ExpandGroupedWeights(aEncoding,Data,@Tile,UseAVX2);

   // The float fallback overwrites empty positions after the integer product.
   Sums:=@aSums^[Row*length(aRows)];
   for Position:=0 to length(aRows)-1 do begin
    if assigned(aRows[Position]) then begin
     Block:=@aRows[Position][BlockIndex];
     {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
     if UseAVX2 then begin
      Product:=GroupedDotAVX2(@Tile,Block);
     end else
     {$elseif defined(cpuaarch64) and defined(fpc)}
     if aSIMD then begin
      Product:=GroupedDotNEON(@Tile,Block);
     end else
     {$ifend}
     begin
      Product:=GroupedDotPascal(@Tile,Block);
     end;
     Sums^[Position]:=Sums^[Position]+Product;
    end;
   end;

  end;
  Source:=@Source^[Bytes];
  dec(Remaining,256);
  inc(BlockIndex);

 end;

end;

end.
