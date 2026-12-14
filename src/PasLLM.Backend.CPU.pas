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
unit PasLLM.Backend.CPU;
{$i PasLLM.inc}

interface

uses SysUtils,
     Math,
     PasMP,
     PasLLM.Types,
     PasLLM.Tensor,
     PasLLM.Graph,
     PasLLM.Backend;

type TPasLLMTransform=(ShiftedExp,Sigmoid,SoftCap);

// ShiftedExp expects the maximum of the input range. SoftCap expects a positive limit.
procedure PasLLMTransform(const aValues:PPasLLMFloatArray;const aCount:TPasLLMSizeInt;
                          const aMode:TPasLLMTransform;const aParameter:TPasLLMFloat);

type // State shared by the parallel loops of one node
     TPasLLMBackendCPUJob=record
      Tensor:TPasLLMGraphTensor; // Node being computed
      Column:TPasLLMSizeInt; // Column of the node being computed
      Output:PPasLLMFloatArray; // Output column of a MatMul
      Weight:TPasLLMTensor; // Weight of a MatMul
      Activations:TPasLLMTensor; // Quantized input column of a MatMul
      CountInputs:TPasLLMSizeInt; // Input size of a MatMul
      Queries:PPasLLMFloatArray; // Query column of an attention
      Scores:PPasLLMFloatArray; // Score rows of an attention, one per query head
      KeyBase:PPasLLMFloatArray; // First key row an attention column sees
      ValueBase:PPasLLMFloatArray; // First value row an attention column sees
      KVLen:TPasLLMSizeInt; // Key and value rows an attention column sees
      IsSliding:Boolean; // True for a sliding window layer
      ChunkLength:TPasLLMSizeInt; // Chunk length of chunked sliding windows
      RoPECache:PPasLLMFloatArray; // Sine and cosine pairs of the position of a RoPE column
     end;
     PPasLLMBackendCPUJob=^TPasLLMBackendCPUJob;

     { TPasLLMBackendCPU }
     TPasLLMBackendCPU=class(TPasLLMBackend)
      private
       fPasMPInstance:TPasMP; // Worker threads, nil for single threaded execution
       fUseAssembler:Boolean; // False selects the Pascal kernels where they are available separately, for the compare mode
       fAttentionScores:TPasLLMFloatDynamicArray; // Score rows of the attention
       fRoPECache:TPasLLMFloatDynamicArray; // Sine and cosine pairs of the current position
       procedure RunParallel(const aJob:pointer;const aCount,aGranularity:TPasLLMSizeInt;const aMethod:TPasMPParallelForMethod);
       function HeadGranularity(const aCount,aLimit:TPasLLMSizeInt):TPasLLMSizeInt;
       procedure MatMulParallelForMethod(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
       procedure MatMulBlockRows(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
       procedure RMSNormParallelForMethod(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
       procedure RoPEParallelForMethod(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
       procedure AttentionParallelForMethod(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
       procedure ComputeFill(const aTensor:TPasLLMGraphTensor);
       procedure ComputeGetRows(const aTensor:TPasLLMGraphTensor);
       procedure ComputeQuantize(const aTensor:TPasLLMGraphTensor);
       procedure ComputeMatMul(const aTensor:TPasLLMGraphTensor);
       procedure ComputeShortMatMul(const aTensor:TPasLLMGraphTensor;const aGranularity:TPasLLMSizeInt);
       procedure ComputeAdd(const aTensor:TPasLLMGraphTensor);
       procedure ComputeScale(const aTensor:TPasLLMGraphTensor);
       procedure ComputeClip(const aTensor:TPasLLMGraphTensor);
       procedure ComputeRMSNorm(const aTensor:TPasLLMGraphTensor);
       procedure ComputeRoPE(const aTensor:TPasLLMGraphTensor);
       procedure ComputeCopy(const aTensor:TPasLLMGraphTensor);
       procedure ComputeRotateSinks(const aTensor:TPasLLMGraphTensor);
       procedure ComputeAttention(const aTensor:TPasLLMGraphTensor);
       procedure ComputeGatedActivation(const aTensor:TPasLLMGraphTensor);
       procedure ComputeExpertGate(const aTensor:TPasLLMGraphTensor);
       procedure ComputeSoftcap(const aTensor:TPasLLMGraphTensor);
      public
       constructor Create(const aPasMPInstance:TPasMP;const aUseAssembler:Boolean=true); reintroduce;
       destructor Destroy; override;
       function Supports(const aTensor:TPasLLMGraphTensor):Boolean; override;
       procedure Compute(const aTensor:TPasLLMGraphTensor); override;
       procedure ComputeReference(const aTensor:TPasLLMGraphTensor;const aTarget:TPasLLMBackend); override;
      public
       property PasMPInstance:TPasMP read fPasMPInstance;
       property UseAssembler:Boolean read fUseAssembler write fUseAssembler;
     end;

procedure RMSNorm(const aO,aX,aWeight:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
procedure RMSNormNoWeights(const aO,aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
procedure ClipFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aMin,aMax:TPasLLMFloat); overload;
procedure ClipFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aClipValue:TPasLLMFloat); overload;
procedure AddFloats(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt);
procedure AddFloatsWithFactor(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat);
procedure SoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt);
procedure VocabularySoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aPool:TPasMP);
// The same values as dividing every logit by aTemperature followed by VocabularySoftMax
procedure VocabularySoftMaxWithTemperature(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aTemperature:TPasLLMFloat;const aPool:TPasMP);
function CheckNaNs(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt):Boolean;
procedure QuantizedMatMul(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32);

procedure CachedRoPEPrepare(const aSinusCosinusVector:PPasLLMFloatArray;const aHeadDim,aPosition:TPasLLMInt32;const aTheta:TPasLLMFloat;const aRotaryDim:TPasLLMInt32);
procedure CachedRoPESingleHeadInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32);
procedure CachedRoPESingleHeadNonInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32);
procedure CachedRoPESingleHead(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32;const aNonInterleaved:Boolean);
procedure CachedRoPEMultiHeads(const aVector,aRoPECache:PPasLLMFloatArray;const aCountHeads,aHeadDim,aRotaryDim:TPasLLMInt32;const aNonInterleaved:Boolean);
procedure Attention(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32;const aAttnLogitSoftcapping:TPasLLMFloat);
procedure AttentionChunked(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen,aChunkLen:TPasLLMInt32;const aAttnLogitSoftcapping:TPasLLMFloat);
procedure AttentionDispatch(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32;const aSWAType:TPasLLMSWAType;const aIsSliding:Boolean;const aChunkLen:TPasLLMInt32;const aAttnLogitSoftcapping:TPasLLMFloat);
procedure DoaGEGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
procedure DoSwiGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
function GELU(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function SILU(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function XIELU(const aValue,aAlphaP,aAlphaN,aBeta,aEpsilon:TPasLLMFloat):TPasLLMFloat; inline;
function RELU(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function RELU2(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function SWISH(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function SoftPlus(const aValue:TPasLLMFloat;const aBeta:TPasLLMFloat=1.0;const aThreshold:TPasLLMFloat=20.0):TPasLLMFloat; inline;
function MISH(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function LINEAR(const aValue:TPasLLMFloat):TPasLLMFloat; inline;

// Pascal reference kernels, the fallback of the assembler kernels and the measure they are tested against
function PascalDotProductQ3F8Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductQ3F8F8E5M2(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductQ6F16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductQ7F8Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductQ40Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductQ40NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductQ41NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductQ42NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductQ43NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductQ80Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductF8E5M2Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductF8E5M2F8E5M2(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductBF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
function PascalDotProductF32Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
procedure PascalRMSNorm(const aO,aX,aWeight:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
procedure PascalRMSNormNoWeights(const aO,aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
procedure PascalClipFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aMin,aMax:TPasLLMFloat);
procedure PascalAddFloats(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt);
procedure PascalAddFloatsWithFactor(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat);
procedure PascalSoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMInt32);
procedure PascalDoaGEGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
procedure PascalDoSwiGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
procedure PascalAttention(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32);

implementation

uses PasLLM.Backend.CPU.X86,
     PasLLM.Backend.CPU.AArch64;

function PascalDotProductQ3F8Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var CountGroups,GroupIndex,GroupRelativeIndex,Q3F8GroupRelativeIndex:TPasLLMInt32;
    WValue:TPasLLMUInt32;
    WGroup:PPasLLMUInt32;
    XGroup:PPasLLMUInt8;
    Sum:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to CountGroups-1 do begin
  WGroup:=PPasLLMUInt32(@PPasLLMUInt8Array(aW)^[GroupIndex*(GroupSize shr 1)]); // Pointer to the current group in w (Q3F8)
  XGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x (Q80)
  Sum:=0.0; // Initialize the sum for this group
  GroupRelativeIndex:=0;
  while GroupRelativeIndex<GroupSize do begin
   // Q3F8 is quantized in groups of 8, so we process 4 groups of 8 values at a time
   for Q3F8GroupRelativeIndex:=0 to 3 do begin
    // Calculate the dot product for the current group
    WValue:=PPasLLMUInt32(WGroup)^; inc(WGroup);
    Sum:=Sum+(
     ((TPasLLMInt32((WValue shr (8+(0*3))) and $07)-4)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[0])))+
     ((TPasLLMInt32((WValue shr (8+(1*3))) and $07)-4)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[1])))+
     ((TPasLLMInt32((WValue shr (8+(2*3))) and $07)-4)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[2])))+
     ((TPasLLMInt32((WValue shr (8+(3*3))) and $07)-4)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[3])))+
     ((TPasLLMInt32((WValue shr (8+(4*3))) and $07)-4)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[4])))+
     ((TPasLLMInt32((WValue shr (8+(5*3))) and $07)-4)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[5])))+
     ((TPasLLMInt32((WValue shr (8+(6*3))) and $07)-4)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[6])))+
     ((TPasLLMInt32((WValue shr (8+(7*3))) and $07)-4)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[7])))
    )*(FP8E5M2ToFloat32Table[WValue and $ff]*-0.25);
    inc(XGroup,8);
   end;
   inc(GroupRelativeIndex,32);
  end;
  result:=result+(Sum*ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(XGroup))^)); // Scale the sum and add it to the result
 end;
end;

function PascalDotProductQ3F8F8E5M2(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var CountGroups,GroupIndex,GroupRelativeIndex,Q3F8GroupRelativeIndex:TPasLLMInt32;
    WValue:TPasLLMUInt32;
    WGroup:PPasLLMUInt32;
    XGroup:PPasLLMUInt8;
    Sum:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to CountGroups-1 do begin
  WGroup:=PPasLLMUInt32(@PPasLLMUInt8Array(aW)^[GroupIndex*(GroupSize shr 1)]); // Pointer to the current group in w (Q3F8)
  XGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aX)^[GroupIndex*GroupSize]); // Pointer to the current group in x (F8E5M2)
  Sum:=0.0; // Initialize the sum for this group
  GroupRelativeIndex:=0;
  while GroupRelativeIndex<GroupSize do begin
   // Q3F8 is quantized in groups of 8, so we process 4 groups of 8 values at a time
   for Q3F8GroupRelativeIndex:=0 to 3 do begin
    // Calculate the dot product for the current group
    WValue:=PPasLLMUInt32(WGroup)^; inc(WGroup);
    Sum:=Sum+(
     ((TPasLLMInt32((WValue shr (8+(0*3))) and $07)-4)*FP8E5M2ToFloat32Table[PPasLLMUInt8Array(Pointer(XGroup))^[0]])+
     ((TPasLLMInt32((WValue shr (8+(1*3))) and $07)-4)*FP8E5M2ToFloat32Table[PPasLLMUInt8Array(Pointer(XGroup))^[1]])+
     ((TPasLLMInt32((WValue shr (8+(2*3))) and $07)-4)*FP8E5M2ToFloat32Table[PPasLLMUInt8Array(Pointer(XGroup))^[2]])+
     ((TPasLLMInt32((WValue shr (8+(3*3))) and $07)-4)*FP8E5M2ToFloat32Table[PPasLLMUInt8Array(Pointer(XGroup))^[3]])+
     ((TPasLLMInt32((WValue shr (8+(4*3))) and $07)-4)*FP8E5M2ToFloat32Table[PPasLLMUInt8Array(Pointer(XGroup))^[4]])+
     ((TPasLLMInt32((WValue shr (8+(5*3))) and $07)-4)*FP8E5M2ToFloat32Table[PPasLLMUInt8Array(Pointer(XGroup))^[5]])+
     ((TPasLLMInt32((WValue shr (8+(6*3))) and $07)-4)*FP8E5M2ToFloat32Table[PPasLLMUInt8Array(Pointer(XGroup))^[6]])+
     ((TPasLLMInt32((WValue shr (8+(7*3))) and $07)-4)*FP8E5M2ToFloat32Table[PPasLLMUInt8Array(Pointer(XGroup))^[7]])
    )*(FP8E5M2ToFloat32Table[WValue and $ff]*-0.25);
    inc(XGroup,8);
   end;
   inc(GroupRelativeIndex,32);
  end;
  result:=result+Sum;
 end;
end;

function PascalDotProductQ6F16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var CountGroups,GroupIndex,GroupRelativeIndex,Q6F16GroupRelativeIndex:TPasLLMInt32;
    WValue:TPasLLMUInt64;
    WGroup:PPasLLMUInt64;
    XGroup:PPasLLMUInt8;
    Sum:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to CountGroups-1 do begin
  WGroup:=PPasLLMUInt64(@PPasLLMUInt8Array(aW)^[GroupIndex*GroupSize]); // Pointer to the current group in w (Q6F16)
  XGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x (Q80)
  Sum:=0.0; // Initialize the sum for this group
  GroupRelativeIndex:=0;
  while GroupRelativeIndex<GroupSize do begin
   // Q6F16 is quantized in groups of 8, so we process 4 groups of 8 values at a time
   for Q6F16GroupRelativeIndex:=0 to 3 do begin
    // Calculate the dot product for the current group
    WValue:=PPasLLMUInt64(WGroup)^; inc(WGroup);
    Sum:=Sum+(
     ((TPasLLMInt32((WValue shr (16+(0*6))) and $3f)-32)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[0])))+
     ((TPasLLMInt32((WValue shr (16+(1*6))) and $3f)-32)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[1])))+
     ((TPasLLMInt32((WValue shr (16+(2*6))) and $3f)-32)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[2])))+
     ((TPasLLMInt32((WValue shr (16+(3*6))) and $3f)-32)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[3])))+
     ((TPasLLMInt32((WValue shr (16+(4*6))) and $3f)-32)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[4])))+
     ((TPasLLMInt32((WValue shr (16+(5*6))) and $3f)-32)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[5])))+
     ((TPasLLMInt32((WValue shr (16+(6*6))) and $3f)-32)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[6])))+
     ((TPasLLMInt32((WValue shr (16+(7*6))) and $3f)-32)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[7])))
    )*(ConvertFloat16ToFloat32(WValue and $ffff)*-0.03125);
    inc(XGroup,8);
   end;
   inc(GroupRelativeIndex,32);
  end;
  result:=result+(Sum*ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(XGroup))^)); // Scale the sum and add it to the result
 end;
end;

function PascalDotProductQ7F8Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var CountGroups,GroupIndex,GroupRelativeIndex,Q7F8GroupRelativeIndex:TPasLLMInt32;
    WValue:TPasLLMUInt64;
    WGroup:PPasLLMUInt64;
    XGroup:PPasLLMUInt8;
    Sum:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to CountGroups-1 do begin
  WGroup:=PPasLLMUInt64(@PPasLLMUInt8Array(aW)^[GroupIndex*GroupSize]); // Pointer to the current group in w (Q7F8)
  XGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x (Q80)
  Sum:=0.0; // Initialize the sum for this group
  GroupRelativeIndex:=0;
  while GroupRelativeIndex<GroupSize do begin
   // Q7F8 is quantized in groups of 8, so we process 4 groups of 8 values at a time
   for Q7F8GroupRelativeIndex:=0 to 3 do begin
    // Calculate the dot product for the current group
    WValue:=PPasLLMUInt64(WGroup)^; inc(WGroup);
    Sum:=Sum+(
     ((TPasLLMInt32((WValue shr (8+(0*7))) and $7f)-64)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[0])))+
     ((TPasLLMInt32((WValue shr (8+(1*7))) and $7f)-64)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[1])))+
     ((TPasLLMInt32((WValue shr (8+(2*7))) and $7f)-64)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[2])))+
     ((TPasLLMInt32((WValue shr (8+(3*7))) and $7f)-64)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[3])))+
     ((TPasLLMInt32((WValue shr (8+(4*7))) and $7f)-64)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[4])))+
     ((TPasLLMInt32((WValue shr (8+(5*7))) and $7f)-64)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[5])))+
     ((TPasLLMInt32((WValue shr (8+(6*7))) and $7f)-64)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[6])))+
     ((TPasLLMInt32((WValue shr (8+(7*7))) and $7f)-64)*TPasLLMInt32(TPasLLMInt8(PPasLLMInt8Array(Pointer(XGroup))^[7])))
    )*(FP8E5M2ToFloat32Table[WValue and $ff]*-0.015625);
    inc(XGroup,8);
   end;
   inc(GroupRelativeIndex,32);
  end;
  result:=result+(Sum*ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(XGroup))^)); // Scale the sum and add it to the result
 end;
end;

function PascalDotProductQ40Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
      HalfGroupSize=GroupSize shr 1;
var CountGroups,GroupIndex,HalfGroupRelativeIndex:TPasLLMInt32;
    WValue:TPasLLMUInt8;
    WGroup,XGroup:PPasLLMUInt8;
    Scale:TPasLLMFloat;
    Sum:TPasLLMInt32;
begin
 CountGroups:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to CountGroups-1 do begin
  WGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aW)^[GroupIndex*(HalfGroupSize+2)]); // Pointer to the current group in w (Q40)
  XGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x (Q80)
  Sum:=0; // Initialize the sum for this group
  for HalfGroupRelativeIndex:=0 to HalfGroupSize-1 do begin
   // Calculate the dot product for the current group
   WValue:=WGroup^; inc(WGroup);
   inc(Sum,((TPasLLMInt32(WValue and $0f)-8)*TPasLLMInt32(PPasLLMInt8(Pointer(XGroup))^))); inc(XGroup);
   inc(Sum,((TPasLLMInt32(WValue shr 4)-8)*TPasLLMInt32(PPasLLMInt8(Pointer(XGroup))^))); inc(XGroup);
  end;
  // Get the scale factors from the end of the groups
  Scale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(WGroup))^)*
         ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(XGroup))^);
  // Scale the sum and add it to the result
  result:=result+(Sum*Scale);
 end;
end;

function PascalDotProductQ40NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
      HalfGroupSize=GroupSize shr 1;
var CountGroups,GroupIndex,HalfGroupRelativeIndex:TPasLLMInt32;
    WValue:TPasLLMUInt8;
    WGroup,XGroup:PPasLLMUInt8;
    Scale:TPasLLMFloat;
    Sum:TPasLLMInt32;
begin
 CountGroups:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to CountGroups-1 do begin
  WGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aW)^[GroupIndex*(HalfGroupSize+2)]); // Pointer to the current group in w (Q40)
  XGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x (Q80)
  Sum:=0; // Initialize the sum for this group
  for HalfGroupRelativeIndex:=0 to HalfGroupSize-1 do begin
   // Calculate the dot product for the current group
   WValue:=WGroup^; inc(WGroup);
   inc(Sum,Q40NLLookUpTable[WValue and $0f]*TPasLLMInt32(PPasLLMInt8(Pointer(XGroup))^)); inc(XGroup);
   inc(Sum,Q40NLLookUpTable[WValue shr 4]*TPasLLMInt32(PPasLLMInt8(Pointer(XGroup))^)); inc(XGroup);
  end;
  // Get the scale factors from the end of the groups
  Scale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(WGroup))^)*
         ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(XGroup))^)*
         Q40NLInverseScale;
  // Scale the sum and add it to the result
  result:=result+(Sum*Scale);
 end;
end;

function PascalDotProductQ41NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
      HalfGroupSize=GroupSize shr 1;
var CountGroups,GroupIndex,HalfGroupRelativeIndex:TPasLLMInt32;
    WValue:TPasLLMUInt8;
    WGroup,XGroup:PPasLLMUInt8;
    Scale:TPasLLMFloat;
    Sum:TPasLLMInt32;
begin
 CountGroups:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to CountGroups-1 do begin
  WGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aW)^[GroupIndex*(HalfGroupSize+2)]); // Pointer to the current group in w (Q40)
  XGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x (Q80)
  Sum:=0; // Initialize the sum for this group
  for HalfGroupRelativeIndex:=0 to HalfGroupSize-1 do begin
   // Calculate the dot product for the current group
   WValue:=WGroup^; inc(WGroup);
   inc(Sum,Q41NLLookUpTable[WValue and $0f]*TPasLLMInt32(PPasLLMInt8(Pointer(XGroup))^)); inc(XGroup);
   inc(Sum,Q41NLLookUpTable[WValue shr 4]*TPasLLMInt32(PPasLLMInt8(Pointer(XGroup))^)); inc(XGroup);
  end;
  // Get the scale factors from the end of the groups
  Scale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(WGroup))^)*
         ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(XGroup))^)*
         Q41NLInverseScale;
  // Scale the sum and add it to the result
  result:=result+(Sum*Scale);
 end;
end;

function PascalDotProductQ42NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
      HalfGroupSize=GroupSize shr 1;
      OneOver127=1.0/127.0;
var CountGroups,GroupIndex,HalfGroupRelativeIndex:TPasLLMInt32;
    WValue:TPasLLMUInt8;
    WGroup,XGroup:PPasLLMUInt8;
    WScale,WCurve,XScale,Sum:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to CountGroups-1 do begin
  WGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aW)^[GroupIndex*(HalfGroupSize+2)]); // Pointer to the current group in w (Q42NL)
  WScale:=FP8E5M2ToFloat32Table[PPasLLMUInt8(Pointer(@PPasLLMUInt8Array(WGroup)^[HalfGroupSize]))^]; // Get the scale factor from the end of the group in w (Q42NL)
  WCurve:=PPasLLMInt8(@PPasLLMUInt8Array(WGroup)^[HalfGroupSize+1])^*OneOver127; // Get the WCurve factor from the end of the group
  XGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x (Q80)
  XScale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@PPasLLMUInt8Array(XGroup)^[GroupSize]))^); // Get the scale factor from the end of the group in x (Q80)
  Sum:=0.0; // Initialize the sum for this group
  for HalfGroupRelativeIndex:=0 to HalfGroupSize-1 do begin
   // Calculate the dot product for the current group
   WValue:=WGroup^; inc(WGroup);
   Sum:=Sum+((DecodeQ42NLValueNibble(WValue and $0f,WCurve)*WScale)*(PPasLLMInt8(Pointer(XGroup))^*XScale)); inc(XGroup);
   Sum:=Sum+((DecodeQ42NLValueNibble(WValue shr 4,WCurve)*WScale)*(PPasLLMInt8(Pointer(XGroup))^*XScale)); inc(XGroup);
  end;
  // Add sum to the result
  result:=result+Sum;
 end;
end;

function PascalDotProductQ43NLQ80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
      HalfGroupSize=GroupSize shr 1;
      OneOver127=1.0/127.0;
var CountGroups,GroupIndex,HalfGroupRelativeIndex:TPasLLMInt32;
    WValue:TPasLLMUInt8;
    WGroup,XGroup:PPasLLMUInt8;
    WScale,WCurve,XScale,Sum:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to CountGroups-1 do begin
  WGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aW)^[GroupIndex*(HalfGroupSize+3)]); // Pointer to the current group in w (Q42NL)
  WScale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@PPasLLMUInt8Array(WGroup)^[HalfGroupSize]))^); // Get the scale factor from the end of the group in w (Q43NL)
  WCurve:=PPasLLMInt8(@PPasLLMUInt8Array(WGroup)^[HalfGroupSize+2])^*OneOver127; // Get the WCurve factor from the end of the group
  XGroup:=PPasLLMUInt8(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x (Q80)
  XScale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@PPasLLMUInt8Array(XGroup)^[GroupSize]))^); // Get the scale factor from the end of the group in x (Q80)
  Sum:=0.0; // Initialize the sum for this group
  for HalfGroupRelativeIndex:=0 to HalfGroupSize-1 do begin
   // Calculate the dot product for the current group
   WValue:=WGroup^; inc(WGroup);
   Sum:=Sum+((DecodeQ43NLValueNibble(WValue and $0f,WCurve)*WScale)*(PPasLLMInt8(Pointer(XGroup))^*XScale)); inc(XGroup);
   Sum:=Sum+((DecodeQ43NLValueNibble(WValue shr 4,WCurve)*WScale)*(PPasLLMInt8(Pointer(XGroup))^*XScale)); inc(XGroup);
  end;
  // Add sum to the result
  result:=result+Sum;
 end;
end;

function PascalDotProductQ80Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var GroupCount,GroupIndex,GroupBaseIndex,GroupRelativeIndex:TPasLLMInt32;
    WGroup,XGroup:PPasLLMInt8Array;
    Scale:TPasLLMFloat;
    Sum:TPasLLMInt32;
begin
 GroupCount:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to GroupCount-1 do begin
  GroupBaseIndex:=GroupIndex*(GroupSize+2); // Calculate the offset for the current group
  WGroup:=Pointer(@PPasLLMUInt8Array(aW)^[GroupBaseIndex]); // Pointer to the current group in w
  XGroup:=Pointer(@PPasLLMUInt8Array(aX)^[GroupBaseIndex]); // Pointer to the current group in x
  Sum:=0; // Initialize the sum for this group
  for GroupRelativeIndex:=0 to GroupSize-1 do begin
   // Calculate the dot product for the current group
   inc(Sum,TPasLLMInt32(TPasLLMInt8(WGroup^[GroupRelativeIndex]))*TPasLLMInt32(TPasLLMInt8(XGroup^[GroupRelativeIndex])));
  end;
  // Get the scale factors from the end of the groups
  Scale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@PPasLLMUInt8Array(WGroup)^[GroupSize]))^)*
         ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@PPasLLMUInt8Array(XGroup)^[GroupSize]))^);
  // Scale the sum and add it to the result
  result:=result+(Sum*Scale);
 end;
end;

function PascalDotProductF8E5M2Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var GroupCount,GroupIndex,GroupRelativeIndex:TPasLLMInt32;
    WGroup:PPasLLMUInt8Array;
    XGroup:PPasLLMInt8Array;
    Sum:TPasLLMFloat;
begin
 GroupCount:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to GroupCount-1 do begin
  WGroup:=Pointer(@PPasLLMUInt8Array(aW)^[GroupIndex*GroupSize]); // Pointer to the current group in w
  XGroup:=Pointer(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x
  Sum:=0.0; // Initialize the sum for this group
  for GroupRelativeIndex:=0 to GroupSize-1 do begin
   // Calculate the dot product for the current group
   Sum:=Sum+(FP8E5M2Q80MulTable[WGroup^[GroupRelativeIndex],TPasLLMUInt8(XGroup^[GroupRelativeIndex])]);
  end;
  // Scale the sum and add it to the result
  result:=result+(Sum*ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@PPasLLMUInt8Array(XGroup)^[GroupSize]))^));
 end;
end;

function PascalDotProductF8E5M2F8E5M2(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var GroupCount,GroupIndex,GroupBaseIndex,GroupRelativeIndex:TPasLLMInt32;
    WGroup,XGroup:PPasLLMUInt8Array;
    Sum:TPasLLMFloat;
begin
 GroupCount:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to GroupCount-1 do begin
  GroupBaseIndex:=GroupIndex*GroupSize; // Calculate the offset for the current group
  WGroup:=Pointer(@PPasLLMUInt8Array(aW)^[GroupBaseIndex]); // Pointer to the current group in w
  XGroup:=Pointer(@PPasLLMUInt8Array(aX)^[GroupBaseIndex]); // Pointer to the current group in x
  Sum:=0.0; // Initialize the sum for this group
  for GroupRelativeIndex:=0 to GroupSize-1 do begin
   // Calculate the dot product for the current group
   Sum:=Sum+(FP8E5M2FP8E5M2MulTable[WGroup^[GroupRelativeIndex],XGroup^[GroupRelativeIndex]]);
  end;
  // Scale the sum and add it to the result
  result:=result+Sum;
 end;
end;

function PascalDotProductBF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var GroupCount,GroupIndex,GroupRelativeIndex:TPasLLMInt32;
    WGroup:PPasLLMUInt16Array;
    XGroup:PPasLLMInt8Array;
    Sum:TPasLLMFloat;
begin
 GroupCount:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to GroupCount-1 do begin
  WGroup:=Pointer(@PPasLLMUInt8Array(aW)^[GroupIndex*(GroupSize*2)]); // Pointer to the current group in w
  XGroup:=Pointer(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x
  Sum:=0.0; // Initialize the sum for this group
  for GroupRelativeIndex:=0 to GroupSize-1 do begin
   // Calculate the dot product for the current group
   Sum:=Sum+(ConvertBFloat16ToFloat32(WGroup^[GroupRelativeIndex])*TPasLLMInt32(TPasLLMInt8(XGroup^[GroupRelativeIndex])));
  end;
  // Scale the sum and add it to the result
  result:=result+(Sum*ConvertFloat16ToFloat32(PPasLLMUInt64(Pointer(@PPasLLMUInt8Array(XGroup)^[GroupSize]))^));
 end;
end;

function PascalDotProductF16Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var GroupCount,GroupIndex,GroupRelativeIndex:TPasLLMInt32;
    WGroup:PPasLLMUInt16Array;
    XGroup:PPasLLMInt8Array;
    Sum:TPasLLMFloat;
begin
 GroupCount:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to GroupCount-1 do begin
  WGroup:=Pointer(@PPasLLMUInt8Array(aW)^[GroupIndex*(GroupSize*2)]); // Pointer to the current group in w
  XGroup:=Pointer(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x
  Sum:=0.0; // Initialize the sum for this group
  for GroupRelativeIndex:=0 to GroupSize-1 do begin
   // Calculate the dot product for the current group
   Sum:=Sum+(ConvertFloat16ToFloat32(WGroup^[GroupRelativeIndex])*TPasLLMInt32(TPasLLMInt8(XGroup^[GroupRelativeIndex])));
  end;
  // Scale the sum and add it to the result
  result:=result+(Sum*ConvertFloat16ToFloat32(PPasLLMUInt64(Pointer(@PPasLLMUInt8Array(XGroup)^[GroupSize]))^));
 end;
end;

function PascalDotProductF32Q80(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32;
var GroupCount,GroupIndex,GroupRelativeIndex:TPasLLMInt32;
    WGroup:PPasLLMFloatArray;
    XGroup:PPasLLMInt8Array;
    Sum:TPasLLMFloat;
begin
 GroupCount:=Count div GroupSize; // Number of groups
 result:=0.0; // Initialize the result to zero
 for GroupIndex:=0 to GroupCount-1 do begin
  WGroup:=Pointer(@PPasLLMUInt8Array(aW)^[GroupIndex*(GroupSize*SizeOf(TPasLLMFloat))]); // Pointer to the current group in w
  XGroup:=Pointer(@PPasLLMUInt8Array(aX)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in x
  Sum:=0.0; // Initialize the sum for this group
  for GroupRelativeIndex:=0 to GroupSize-1 do begin
   // Calculate the dot product for the current group
   Sum:=Sum+(WGroup^[GroupRelativeIndex]*TPasLLMInt32(TPasLLMInt8(XGroup^[GroupRelativeIndex])));
  end;
  // Scale the sum and add it to the result
  result:=result+(Sum*ConvertFloat16ToFloat32(PPasLLMUInt64(Pointer(@PPasLLMUInt8Array(XGroup)^[GroupSize]))^));
 end;
end;

procedure PascalRMSNorm(const aO,aX,aWeight:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
var Index:TPasLLMSizeInt;
    SumSquares:TPasLLMFloat;
begin
 SumSquares:=0.0; // Initialize the sum of squares
 for Index:=0 to aSize-1 do begin
  SumSquares:=SumSquares+sqr(aX^[Index]); // Calculate the sum of squares
 end;
 SumSquares:=1.0/sqrt((SumSquares/aSize)+aNormEps); // Normalize the sum of squares and add a small epsilon to avoid division by zero
 for Index:=0 to aSize-1 do begin
  aO^[Index]:=aWeight^[Index]*(SumSquares*aX^[Index]); // Normalize and scale the output
 end;
end;

procedure RMSNorm(const aO,aX,aWeight:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
begin
{$if defined(cpuamd64)}
 if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
  AMD64RMSNorm(aO,aX,aWeight,aSize,aNormEps);
 end else begin
  PascalRMSNorm(aO,aX,aWeight,aSize,aNormEps);
 end;
{$elseif defined(cpuaarch64)}
 AArch64RMSNorm(aO,aX,aWeight,aSize,aNormEps);
{$else}
 PascalRMSNorm(aO,aX,aWeight,aSize,aNormEps);
{$ifend}
end;

procedure PascalRMSNormNoWeights(const aO,aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
var Index:TPasLLMSizeInt;
    SumSquares:TPasLLMFloat;
begin
 SumSquares:=0.0; // Initialize the sum of squares
 for Index:=0 to aSize-1 do begin
  SumSquares:=SumSquares+sqr(aX^[Index]); // Calculate the sum of squares
 end;
 SumSquares:=1.0/sqrt((SumSquares/aSize)+aNormEps); // Normalize the sum of squares and add a small epsilon to avoid division by zero
 for Index:=0 to aSize-1 do begin
  aO^[Index]:=SumSquares*aX^[Index]; // Normalize and scale the output
 end;
end;

procedure RMSNormNoWeights(const aO,aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aNormEps:TPasLLMFloat);
begin
{$if defined(cpuamd64)}
 if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
  AMD64RMSNormNoWeights(aO,aX,aSize,aNormEps);
 end else begin
  PascalRMSNormNoWeights(aO,aX,aSize,aNormEps);
 end;
{$elseif defined(cpuaarch64)}
 AArch64RMSNormNoWeights(aO,aX,aSize,aNormEps);
{$else}
 PascalRMSNormNoWeights(aO,aX,aSize,aNormEps);
{$ifend}
end;

procedure PascalClipFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aMin,aMax:TPasLLMFloat);
var Index:TPasLLMSizeInt;
    Value:TPasLLMFloat;
begin
 for Index:=0 to aSize-1 do begin
  Value:=aX^[Index]; // Get the current value
  if Value<aMin then begin
   aX^[Index]:=aMin; // Clip to minimum if below threshold
  end else if Value>aMax then begin
   aX^[Index]:=aMax; // Clip to maximum if above threshold
  end;
 end;
end;

procedure ClipFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aMin,aMax:TPasLLMFloat); overload;
begin
{$if defined(cpuamd64)}
 if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
  AMD64ClipFloats(aX,aSize,aMin,aMax);
 end else{$ifend}begin
  PascalClipFloats(aX,aSize,aMin,aMax);
 end;
end;

procedure ClipFloats(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aClipValue:TPasLLMFloat); overload;
begin
 ClipFloats(aX,aSize,-aClipValue,aClipValue); // Call the overloaded method with min and max values
end;

procedure PascalAddFloats(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aSize-1 do begin
  aX^[Index]:=aX^[Index]+aY^[Index]; // Add the values from aX to aY
 end;
end;

procedure AddFloats(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt);
begin
{$if defined(cpuamd64)}
 if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
  AMD64AddFloats(aX,aY,aSize);
 end else begin
  PascalAddFloats(aX,aY,aSize);
 end;
{$elseif defined(cpuaarch64)}
 AArch64AddFloats(aX,aY,aSize);
{$else}
 PascalAddFloats(aX,aY,aSize);
{$ifend}
end;

procedure PascalAddFloatsWithFactor(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aSize-1 do begin
  aX^[Index]:=aX^[Index]+(aY^[Index]*aScale); // Add the scaled values from aY to aX
 end;
end;

procedure AddFloatsWithFactor(const aX,aY:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aScale:TPasLLMFloat);
begin
{$if defined(cpuamd64)}
 if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
  AMD64AddFloatsWithFactor(aX,aY,aSize,aScale);
 end else begin
  PascalAddFloatsWithFactor(aX,aY,aSize,aScale);
 end;
{$elseif defined(cpuaarch64)}
 AArch64AddFloatsWithFactor(aX,aY,aSize,aScale);
{$else}
 PascalAddFloatsWithFactor(aX,aY,aSize,aScale);
{$ifend}
end;

procedure PascalSoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMInt32);
var Index:TPasLLMSizeInt;
    MaxValue,Sum:TPasLLMFloat;
begin

 // Find the maximum value in the array for numerical stability
 MaxValue:=aX^[0]; // Initialize the max value to the first element
 for Index:=1 to aSize-1 do begin
  if MaxValue<aX^[Index] then begin
   MaxValue:=aX^[Index]; // Update the max value if the current element is greater
  end;
 end;

 // Exponentiate and sum the values
 Sum:=0.0; // Initialize the sum to zero
 for Index:=0 to aSize-1 do begin
  aX^[Index]:=exp(aX^[Index]-MaxValue); // Exponentiate the value minus the max value for numerical stability
  Sum:=Sum+aX^[Index]; // Add the exponentiated value to the sum
 end;

 // Normalize the output by dividing each value by the sum
 for Index:=0 to aSize-1 do begin
  aX^[Index]:=aX^[Index]/Sum; // Normalize the output
 end;

end;

procedure SoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt);
begin
{$if defined(cpuamd64)}
 if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
  AMD64SoftMax(aX,aSize);
 end else begin
  PascalSoftMax(aX,aSize);
 end;
{$elseif defined(cpuaarch64)}
 AArch64SoftMax(aX,TPasLLMInt32(aSize));
{$else}
 PascalSoftMax(aX,aSize);
{$ifend}
end;

{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
// Eight nonpositive exponential arguments reduced by a split ln(2). The reduced interval is [-ln(2)/2,ln(2)/2].
procedure TransformAVX2(const aValues:PPasLLMFloatArray;const aCount:TPasLLMSizeInt;
                        const aMode:TPasLLMInt32;const aParameter:TPasLLMFloat);
                        assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const Sign:TPasLLMUInt32=$80000000;
      Bias:TPasLLMUInt32=127;
      Minimum:TPasLLMFloat=-87.33654475;
      Log2E:TPasLLMFloat=1.4426950408889634;
      HighLog:TPasLLMFloat=0.693359375;
      LowLog:TPasLLMFloat=-0.00021219444005469058;
      C7:TPasLLMFloat=0.0001984126984126984;
      C6:TPasLLMFloat=0.001388888888888889;
      C5:TPasLLMFloat=0.008333333333333333;
      C4:TPasLLMFloat=0.04166666666666667;
      C3:TPasLLMFloat=0.16666666666666667;
      Half:TPasLLMFloat=0.5;
      One:TPasLLMFloat=1.0;
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vbroadcastss ymm3,xmm3
@Next:
 vmovups ymm0,[rcx]
 test r8d,r8d
 jnz @Magnitude
 vsubps ymm0,ymm0,ymm3
 jmp @Reduce
@Magnitude:
 cmp r8d,2
 jne @Negative
 vdivps ymm0,ymm0,ymm3
 vaddps ymm0,ymm0,ymm0
@Negative:
 vpbroadcastd ymm1,dword ptr [rip+Sign]
 vorps ymm0,ymm0,ymm1

@Reduce:
 vbroadcastss ymm1,dword ptr [rip+Minimum]
 vcmpps ymm5,ymm0,ymm1,1
 vmaxps ymm0,ymm1,ymm0
 vbroadcastss ymm1,dword ptr [rip+Log2E]
 vmulps ymm1,ymm1,ymm0
 vroundps ymm1,ymm1,0
 vbroadcastss ymm2,dword ptr [rip+HighLog]
 vfnmadd231ps ymm0,ymm1,ymm2
 vbroadcastss ymm2,dword ptr [rip+LowLog]
 vfnmadd231ps ymm0,ymm1,ymm2
 vcvtps2dq ymm1,ymm1
 vpbroadcastd ymm2,dword ptr [rip+Bias]
 vpaddd ymm1,ymm1,ymm2
 vpslld ymm1,ymm1,23

 // The degree-seven polynomial approximates exp(r) before restoring the binary exponent.
 vbroadcastss ymm2,dword ptr [rip+C7]
 vbroadcastss ymm4,dword ptr [rip+C6]
 vfmadd213ps ymm2,ymm0,ymm4
 vbroadcastss ymm4,dword ptr [rip+C5]
 vfmadd213ps ymm2,ymm0,ymm4
 vbroadcastss ymm4,dword ptr [rip+C4]
 vfmadd213ps ymm2,ymm0,ymm4
 vbroadcastss ymm4,dword ptr [rip+C3]
 vfmadd213ps ymm2,ymm0,ymm4
 vbroadcastss ymm4,dword ptr [rip+Half]
 vfmadd213ps ymm2,ymm0,ymm4
 vbroadcastss ymm4,dword ptr [rip+One]
 vfmadd213ps ymm2,ymm0,ymm4
 vfmadd213ps ymm2,ymm0,ymm4
 vmulps ymm2,ymm2,ymm1
 vandnps ymm2,ymm5,ymm2
 test r8d,r8d
 jz @Store

 // Sigmoid and tanh use the sign of the original input, so no positive exponential can overflow.
 vaddps ymm0,ymm4,ymm2
 vmovups ymm5,[rcx]
 cmp r8d,2
 je @Tanh
 vblendvps ymm2,ymm4,ymm2,ymm5
 vdivps ymm2,ymm2,ymm0
 jmp @Store
@Tanh:
 vsubps ymm2,ymm4,ymm2
 vdivps ymm2,ymm2,ymm0
 vpbroadcastd ymm1,dword ptr [rip+Sign]
 vandps ymm1,ymm1,ymm5
 vxorps ymm2,ymm2,ymm1
 vmulps ymm2,ymm2,ymm3
@Store:
 vmovups [rcx],ymm2
 add rcx,32
 sub rdx,8
 jnz @Next
 vzeroupper
end;
{$ifend}

// The scalar tail also serves targets without a vector implementation.
procedure PasLLMTransform(const aValues:PPasLLMFloatArray;const aCount:TPasLLMSizeInt;
                          const aMode:TPasLLMTransform;const aParameter:TPasLLMFloat);
{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
const Features=PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask;
{$ifend}
var Index,First:TPasLLMSizeInt;
    Value:PPasLLMFloat;
    Factor:TPasLLMFloat;
begin

 // Complete vectors only. An unaligned tail never reads past the input.
 First:=0;
 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 if (aCount>=8) and ((PasLLMCPUFeatures and Features)=Features) then begin
  First:=aCount and (not 7);
  TransformAVX2(aValues,First,ord(aMode),aParameter);
 end;
 {$ifend}

 for Index:=First to aCount-1 do begin
  Value:=@aValues^[Index];
  case aMode of
   TPasLLMTransform.ShiftedExp:begin
    Value^:=exp(Value^-aParameter);
   end;
   TPasLLMTransform.Sigmoid:begin
    Factor:=exp(-abs(Value^));
    if Value^<0.0 then begin
     Value^:=Factor/(1.0+Factor);
    end else begin
     Value^:=1.0/(1.0+Factor);
    end;
   end;
   TPasLLMTransform.SoftCap:begin
    Value^:=aParameter*tanh(Value^/aParameter);
   end;
   else begin
   end;
  end;
 end;

end;

{$if defined(cpuamd64)}
type TPasLLMVocabularyExponentials=record
      Values:PPasLLMFloatArray;
      Maximum:TPasLLMFloat;
     end;
     PPasLLMVocabularyExponentials=^TPasLLMVocabularyExponentials;

// Workers start and end on whole vectors, so changing the pool does not change the scalar tail.
procedure ExponentiateVocabularyRange(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                      const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMVocabularyExponentials;
begin
 Job:=aData;
 PasLLMTransform(@Job^.Values^[aFromIndex*8],(aToIndex-aFromIndex+1)*8,TPasLLMTransform.ShiftedExp,Job^.Maximum);
end;
{$ifend}

procedure VocabularySoftMax(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aPool:TPasMP);
begin
 VocabularySoftMaxWithTemperature(aX,aSize,1.0,aPool);
end;

// The sum stays in token order, including for large vocabularies split between workers.
procedure VocabularySoftMaxWithTemperature(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt;const aTemperature:TPasLLMFloat;const aPool:TPasMP);
var Index:TPasLLMSizeInt;
{$if defined(cpuamd64)}
    Job:TPasLLMVocabularyExponentials;
    Blocks,Granularity:TPasLLMSizeInt;
    Sum,Reciprocal:TPasLLMFloat;
{$ifend}
begin

{$if defined(cpuamd64)}
 if (aSize>=8) and ((PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0) then begin

  Job.Values:=aX;
  Job.Maximum:=AMD64DivideMaximum(aX,aSize,aTemperature);
  if (aSize>=65536) and assigned(aPool) and (aPool.CountJobWorkerThreads>1) then begin
   Blocks:=aSize div 8;
   Granularity:=max(1024,1+((Blocks-1) div min(16,aPool.CountJobWorkerThreads)));
   aPool.Invoke(aPool.ParallelFor(@Job,0,Blocks-1,ExponentiateVocabularyRange,Granularity,PasMPDefaultDepth,nil,0,0,0,false));
   if (aSize and 7)<>0 then begin
    PasLLMTransform(@aX^[Blocks*8],aSize and 7,TPasLLMTransform.ShiftedExp,Job.Maximum);
   end;
  end else begin
   PasLLMTransform(aX,aSize,TPasLLMTransform.ShiftedExp,Job.Maximum);
  end;
  Sum:=AMD64SequentialSum(aX,aSize);
  Reciprocal:=1.0/Sum;
  AMD64ScaleFloats(aX,aSize,Reciprocal);
  exit;

 end;
{$ifend}

 if aTemperature<>1.0 then begin
  for Index:=0 to aSize-1 do begin
   aX^[Index]:=aX^[Index]/aTemperature;
  end;
 end;
 SoftMax(aX,aSize);

end;

function CheckNaNs(const aX:PPasLLMFloatArray;const aSize:TPasLLMSizeInt):Boolean;
var Index:TPasLLMSizeInt;
begin
 result:=false;
 for Index:=0 to aSize-1 do begin
  if IsNaN(aX^[Index]) or IsInfinite(aX^[Index]) then begin
   result:=true;
   exit;
  end;
 end;
end;

type TMatMulProc=function(const aXOut,aX,aW:Pointer;const aN,aA,aB:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}

     TDotProduct=function(const aW:Pointer;const aX:Pointer;const Count:TPasLLMInt32):TPasLLMFloat; {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}

     // Unknown, I8, U8, Q3F8, Q6F16, Q7F8, Q40, Q40NL, Q41NL, Q42NL, Q43NL, Q80, F8_E4M3, F8_E5M2, BF16, F16, F32
     TTensorDataTypeMatMulProcMatrix=array[TPasLLMTensorDataType,TPasLLMTensorDataType] of TMatMulProc;
     TTensorDataTypeDotProductMatrix=array[TPasLLMTensorDataType,TPasLLMTensorDataType] of TDotProduct;

var TensorDataTypeMatMulProcMatrix:TTensorDataTypeMatMulProcMatrix;
    TensorDataTypeDotProductMatrix:TTensorDataTypeDotProductMatrix;

procedure InitializeTensorDataTypeMatrices;
var DataTypeX,DataTypeW:TPasLLMTensorDataType;
    MatMulProc:TMatMulProc;
    DotProduct:TDotProduct;
{$ifdef cpuaarch64}
    HasDotProduct:Boolean;
{$endif}
begin
 FillChar(TensorDataTypeMatMulProcMatrix,SizeOf(TTensorDataTypeMatMulProcMatrix),#0);
 FillChar(TensorDataTypeDotProductMatrix,SizeOf(TTensorDataTypeDotProductMatrix),#0);
 for DataTypeX:=Low(TPasLLMTensorDataType) to High(TPasLLMTensorDataType) do begin
  for DataTypeW:=Low(TPasLLMTensorDataType) to High(TPasLLMTensorDataType) do begin
   case DataTypeX of
    TPasLLMTensorDataType.Q80:begin
     case DataTypeW of
      TPasLLMTensorDataType.F8_E5M2:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=nil;
        DotProduct:=@AMD64DotProductF8E5M2Q80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductF8E5M2Q80;
       end;
      end;
      TPasLLMTensorDataType.Q80:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=@AMD64MatMulQ80Q80;
        DotProduct:=@AMD64DotProductQ80Q80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ80Q80;
       end;
      end;
      TPasLLMTensorDataType.Q40:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=@AMD64MatMulQ40Q80;
        DotProduct:=@AMD64DotProductQ40Q80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ40Q80;
       end;
      end;
      TPasLLMTensorDataType.Q40NL:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=@AMD64MatMulQ40NLQ80;
        DotProduct:=@AMD64DotProductQ40NLQ80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ40NLQ80;
       end;
      end;
      TPasLLMTensorDataType.Q41NL:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=@AMD64MatMulQ41NLQ80;
        DotProduct:=@AMD64DotProductQ41NLQ80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ41NLQ80;
       end;
      end;
      TPasLLMTensorDataType.Q42NL:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=@AMD64MatMulQ42NLQ80;
        DotProduct:=@AMD64DotProductQ42NLQ80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ42NLQ80;
       end;
      end;
      TPasLLMTensorDataType.Q43NL:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=@AMD64MatMulQ43NLQ80;
        DotProduct:=@AMD64DotProductQ43NLQ80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ43NLQ80;
       end;
      end;
      TPasLLMTensorDataType.Q3F8:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=@AMD64MatMulQ3F8Q80;
        DotProduct:=@AMD64DotProductQ3F8Q80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ3F8Q80;
       end;
      end;
      TPasLLMTensorDataType.Q6F16:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=nil;
//      DotProduct:=@AMD64DotProductQ6F16Q80;
        DotProduct:=@PascalDotProductQ6F16Q80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ6F16Q80;
       end;
      end;
      TPasLLMTensorDataType.Q7F8:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=nil;
//      DotProduct:=@AMD64DotProductQ7F8Q80;
        DotProduct:=@PascalDotProductQ7F8Q80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ7F8Q80;
       end;
      end;
      TPasLLMTensorDataType.BF16:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=nil;
        DotProduct:=@AMD64DotProductBF16Q80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductBF16Q80;
       end;
      end;
      TPasLLMTensorDataType.F16:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=nil;
        DotProduct:=@AMD64DotProductF16Q80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductF16Q80;
       end;
      end;
      TPasLLMTensorDataType.F32:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=nil;
        DotProduct:=@AMD64DotProductF32Q80;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductF32Q80;
       end;
      end;
      else begin
       MatMulProc:=nil;
       DotProduct:=nil;
      end;
     end;
    end;
    TPasLLMTensorDataType.F8_E5M2:begin
     case DataTypeW of
      TPasLLMTensorDataType.Q3F8:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=@AMD64MatMulQ3F8F8E5M2;
        DotProduct:=@AMD64DotProductQ3F8F8E5M2;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductQ3F8F8E5M2;
       end;
      end;
      TPasLLMTensorDataType.F8_E5M2:begin
      {$if defined(cpuamd64)}
       if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
        MatMulProc:=@AMD64MatMulF8E5M2F8E5M2;
        DotProduct:=@AMD64DotProductF8E5M2F8E5M2;
       end else{$ifend}begin
        MatMulProc:=nil;
        DotProduct:=@PascalDotProductF8E5M2F8E5M2;
       end;
      end;
      else begin
       MatMulProc:=nil;
       DotProduct:=nil;
      end;
     end;
    end;
    else begin
     MatMulProc:=nil;
     DotProduct:=nil;
    end;
   end;
   TensorDataTypeMatMulProcMatrix[DataTypeX,DataTypeW]:=MatMulProc;
   TensorDataTypeDotProductMatrix[DataTypeX,DataTypeW]:=DotProduct;
  end;
 end;
{$ifdef cpuaarch64}
 // NEON is part of every ARMv8-A core, the SDOT instruction is optional
 HasDotProduct:=AArch64HasDotProduct;
 if HasDotProduct then begin
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q80]:=@AArch64DotProductQ80Q80DotProd;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q40]:=@AArch64DotProductQ40Q80DotProd;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q40NL]:=@AArch64DotProductQ40NLQ80DotProd;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q41NL]:=@AArch64DotProductQ41NLQ80DotProd;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q42NL]:=@AArch64DotProductQ42NLQ80DotProd;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q43NL]:=@AArch64DotProductQ43NLQ80DotProd;
 end else begin
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q80]:=@AArch64DotProductQ80Q80;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q40]:=@AArch64DotProductQ40Q80;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q40NL]:=@AArch64DotProductQ40NLQ80;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q41NL]:=@AArch64DotProductQ41NLQ80;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q42NL]:=@AArch64DotProductQ42NLQ80;
  TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.Q43NL]:=@AArch64DotProductQ43NLQ80;
 end;
 TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.BF16]:=@AArch64DotProductBF16Q80;
 TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.F16]:=@AArch64DotProductF16Q80;
 TensorDataTypeDotProductMatrix[TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.F32]:=@AArch64DotProductF32Q80;
{$endif}
end;

procedure QuantizedMatMul(const aXOut:PPasLLMFloatArray;const aX,aW:TPasLLMTensor;const aN,aA,aB:TPasLLMInt32);
var Index,Mul:TPasLLMSizeInt;
    MatMulProc:TMatMulProc;
    DotProduct:TDotProduct;
    XQ,WQ:Pointer;
    WDataTypeData:PPasLLMDataTypeData;
begin
 if (aN>0) and (aA>=0) and (aA<=aB) then begin
  MatMulProc:=TensorDataTypeMatMulProcMatrix[aX.DataType,aW.DataType];
  if assigned(MatMulProc) then begin
   // Use optimized matrix multiplication procedure
   MatMulProc(aXOut,aX.Values,aW.Values,aN,aA,aB);
 //ClearNaNs(@aXOut^[aA],(aB-aA)+1);
  end else begin
   // Otherwise, use a dot product for each output element
   DotProduct:=TensorDataTypeDotProductMatrix[aX.DataType,aW.DataType];
   if assigned(DotProduct) then begin
    WDataTypeData:=@PasLLMTensorDataTypes[aW.DataType];
    Mul:=(aN div WDataTypeData^.GroupSize)*WDataTypeData^.GroupBytes;
    XQ:=aX.Values;
    WQ:=aW.Values;
    for Index:=aA to aB do begin
     aXOut^[Index]:={FlushNaNToZero}(DotProduct(@PPasLLMUInt8Array(WQ)^[Index*Mul],XQ,aN));
    end;
   end;
  end;
 end;
end;

procedure CachedRoPEPrepare(const aSinusCosinusVector:PPasLLMFloatArray;const aHeadDim,aPosition:TPasLLMInt32;const aTheta:TPasLLMFloat;const aRotaryDim:TPasLLMInt32);
var Index:TPasLLMInt32;
    Frequency,Value,Cosinus,Sinus:TPasLLMFloat;
begin

 // Loop through the vector in steps of 2 to apply the rotary positional encoding
 Index:=0;
 while Index<aHeadDim do begin

  // Calculate the frequency based on the head dimension and rotary dimension
  if Index>=aRotaryDim then begin
   Frequency:=0.0;
  end else begin
   Frequency:=Power(aTheta,-(Index/aRotaryDim));
  end;

  // Calculate the value based on the position and frequency
  Value:=aPosition*Frequency;

  // Calculate the sine and cosine of the value
  SinCos(Value,Sinus,Cosinus);

  // Store sinus and cosinus values
  aSinusCosinusVector^[Index]:=Sinus;
  aSinusCosinusVector^[Index+1]:=Cosinus;

  inc(Index,2);

 end;

end;

procedure CachedRoPESingleHeadInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32);
var Index:TPasLLMInt32;
    Cosinus,Sinus,v0,v1:TPasLLMFloat;
begin

 // Loop through the vector in steps of 2 to apply the rotary positional encoding
 Index:=0;
 while Index<aHeadDim do begin

  // Get the sine and cosine values from the RoPE cache
  Sinus:=aRoPECache^[Index];
  Cosinus:=aRoPECache^[Index+1];

  // Get the next two values from the vector
  v0:=aVector^[Index];
  v1:=aVector^[Index+1];

  // Rotate the vector using the sine and cosine values and store the results back in the vector
  aVector^[Index]:=(v0*Cosinus)-(v1*Sinus);
  aVector^[Index+1]:=(v0*Sinus)+(v1*Cosinus);

  inc(Index,2);

 end;

end;

procedure CachedRoPESingleHeadNonInterleaved(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32);
var HalfDim,Index,RotaryIndex:TPasLLMInt32;
    Cosinus,Sinus,v0,v1:TPasLLMFloat;
begin

 // Calculate the half dimension for non-interleaved RoPE
 HalfDim:=aHeadDim shr 1;

 // Loop through the vector to apply the rotary positional encoding
 for Index:=0 to HalfDim-1 do begin

  // Calculate the rotary index based on the current index
  RotaryIndex:=Index shl 1;

  // Get the sine and cosine values from the RoPE cache
  Sinus:=aRoPECache^[RotaryIndex];
  Cosinus:=aRoPECache^[RotaryIndex+1];

  // Get the next two values from the vector
  v0:=aVector^[Index];
  v1:=aVector^[Index+HalfDim];

  // Rotate the vector using the sine and cosine values and store the results back in the vector
  aVector^[Index]:=(v0*Cosinus)-(v1*Sinus);
  aVector^[Index+HalfDim]:=(v0*Sinus)+(v1*Cosinus);

 end;

end;

procedure CachedRoPESingleHead(const aVector,aRoPECache:PPasLLMFloatArray;const aHeadDim,aRotaryDim:TPasLLMInt32;const aNonInterleaved:Boolean);
begin
 if aNonInterleaved then begin
 {$if defined(cpuamd64)}
  if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
   AMD64CachedRoPESingleHeadNonInterleaved(aVector,aRoPECache,aHeadDim,aRotaryDim);
  end else begin
   CachedRoPESingleHeadNonInterleaved(aVector,aRoPECache,aHeadDim,aRotaryDim);
  end;
 {$elseif defined(cpuaarch64)}
  AArch64CachedRoPESingleHeadNonInterleaved(aVector,aRoPECache,aHeadDim,aRotaryDim);
 {$else}
  CachedRoPESingleHeadNonInterleaved(aVector,aRoPECache,aHeadDim,aRotaryDim);
 {$ifend}
 end else begin
 {$if defined(cpuamd64)}
  if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
   AMD64CachedRoPESingleHeadInterleaved(aVector,aRoPECache,aHeadDim,aRotaryDim);
  end else begin
   CachedRoPESingleHeadInterleaved(aVector,aRoPECache,aHeadDim,aRotaryDim);
  end;
 {$elseif defined(cpuaarch64)}
  AArch64CachedRoPESingleHeadInterleaved(aVector,aRoPECache,aHeadDim,aRotaryDim);
 {$else}
  CachedRoPESingleHeadInterleaved(aVector,aRoPECache,aHeadDim,aRotaryDim);
 {$ifend}
 end;
end;

// Applies Rotary Positional Encoding (RoPE) to the vector aVec based on the given parameters
// aCountHeads: Count of heads, aHeadDim: Head dimension for RoPE,
// aPosition: Position in the sequence, aTheta: Frequency scaling factor, aRotaryDim: Rotary dimension
// The function modifies the vector in place by applying the RoPE transformation
// The transformation involves calculating sine and cosine values based on the position and frequency,
// and then rotating the vector elements accordingly.
// The vector is expected to have a length that is a multiple of 2, as it processes pairs of elements at a time.

procedure CachedRoPEMultiHeads(const aVector,aRoPECache:PPasLLMFloatArray;const aCountHeads,aHeadDim,aRotaryDim:TPasLLMInt32;const aNonInterleaved:Boolean);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCountHeads-1 do begin
  CachedRoPESingleHead(@aVector^[Index*aHeadDim],@aRoPECache^[0],aHeadDim,aRotaryDim,aNonInterleaved);
 end;
end;

  
// Applies attention mechanism to the output vector aXOut using the query, key, and value heads
// aAttH: Attention scores, aQH: Query head, aKH: Key head, aVH: Value head
// aHeadDim: Dimension of the attention head, aKVDim: Dimension of key/value, aKVLen: Length of key/value
// The function computes the attention scores by calculating the dot product of the query and key heads,
// applies softmax to the scores for numerical stability, and then mixes the values with the attention weights.
// The result is stored in the output vector aXOut.
// The attention mechanism is crucial for focusing on relevant parts of the input sequence,
// allowing the model to weigh different parts of the input differently based on their relevance to the current context.
// The function uses a scaling factor (sqrt(aHeadDim)) to stabilize the gradients
// and prevent the scores from becoming too large, which can lead to numerical instability during training.
// Attention without softcapping in plain Pascal, the reference of the assembler variants; aAttH receives the
// exponentiated, not yet normalized scores
procedure PascalAttention(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32);
{$define AttentionInlinedSoftMax}
var TimeIndex,HeadIndex:TPasLLMInt32;
    Score,{$ifdef AttentionInlinedSoftMax}ScoreMax,ScoreSum,{$endif}Res:TPasLLMFloat;
begin

{$ifdef AttentionInlinedSoftMax}
 ScoreMax:=-Infinity; // Initialize the maximum score to negative infinity
{$endif}

 for TimeIndex:=0 to aKVLen-1 do begin // Loop through the key/value length

  Score:=0.0; // Initialize the score for this time step

  for HeadIndex:=0 to aHeadDim-1 do begin // Loop through the head dimension
   Score:=Score+(aQH^[HeadIndex]*aKH^[(TimeIndex*aKVDim)+HeadIndex]); // Calculate the dot product of query and key
  end;
  Score:=Score/sqrt(aHeadDim); // Scale the score by the square root of the head dimension
{$ifdef AttentionInlinedSoftMax}
  if (TimeIndex=0) or (ScoreMax<Score) then begin
   ScoreMax:=Score; // Update the maximum score if the current score is greater
  end;
{$endif}
  aAttH^[TimeIndex]:=Score; // Store the score in the attention array
 end;

 // Softmax the scores to get attention weights
{$ifdef AttentionInlinedSoftMax}
 ScoreSum:=0.0; // Initialize the sum of scores to zero
 for TimeIndex:=0 to aKVLen-1 do begin // Loop through the key/value length
  aAttH^[TimeIndex]:=exp(aAttH^[TimeIndex]-ScoreMax); // Exponentiate the score minus the maximum score for numerical stability
  ScoreSum:=ScoreSum+aAttH^[TimeIndex]; // Add the exponentiated score to the sum
 end;
{$else}
 SoftMax(@aAttH^[0],aKVLen);
{$endif}

 // Mix values with attention weights
 for HeadIndex:=0 to aHeadDim-1 do begin // Loop through the head dimension
  Res:=0.0; // Initialize the result for this head
  for TimeIndex:=0 to aKVLen-1 do begin // Loop through the key/value length
   Res:=Res+({$ifdef AttentionInlinedSoftMax}(aAttH^[TimeIndex]/ScoreSum){$else}aAttH^[TimeIndex]{$endif}*aVH^[(TimeIndex*aKVDim)+HeadIndex]); // Mix the value with the attention weight
  end;
  aXOut^[HeadIndex]:=Res; // Store the result in the output array
 end;

end;

procedure Attention(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32;const aAttnLogitSoftcapping:TPasLLMFloat);
var TimeIndex,HeadIndex:TPasLLMInt32;
    Score,Res:TPasLLMFloat;
begin

 if aAttnLogitSoftcapping>0.0 then begin

  for TimeIndex:=0 to aKVLen-1 do begin // Loop through the key/value length   
   Score:=0.0; // Initialize the score for this time step
   for HeadIndex:=0 to aHeadDim-1 do begin // Loop through the head dimension
    Score:=Score+(aQH^[HeadIndex]*aKH^[(TimeIndex*aKVDim)+HeadIndex]); // Calculate the dot product of query and key
   end;
   Score:=Score/sqrt(aHeadDim); // Scale the score by the square root of the head dimension
   Score:=Tanh(Score/aAttnLogitSoftcapping)*aAttnLogitSoftcapping; // Apply softcapping using tanh
   aAttH^[TimeIndex]:=Score;
  end;
   
  SoftMax(@aAttH^[0],aKVLen);

  // Mix values with attention weights
  for HeadIndex:=0 to aHeadDim-1 do begin // Loop through the head dimension
   Res:=0.0; // Initialize the result for this head
   for TimeIndex:=0 to aKVLen-1 do begin // Loop through the key/value length
    Res:=Res+(aAttH^[TimeIndex]*aVH^[(TimeIndex*aKVDim)+HeadIndex]); // Mix the value with the attention weight
   end;
   aXOut^[HeadIndex]:=Res; // Store the result in the output array
  end;

 end else begin

 {$if defined(cpuamd64)}
  if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
   AMD64Attention(aXOut,aAttH,aQH,aKH,aVH,aHeadDim,aKVDim,aKVLen);
  end else begin
   PascalAttention(aXOut,aAttH,aQH,aKH,aVH,aHeadDim,aKVDim,aKVLen);
  end;
 {$elseif defined(cpuaarch64)}
  AArch64Attention(aXOut,aAttH,aQH,aKH,aVH,aHeadDim,aKVDim,aKVLen);
 {$else}
  PascalAttention(aXOut,aAttH,aQH,aKH,aVH,aHeadDim,aKVDim,aKVLen);
 {$ifend}

 end;

end;

procedure AttentionChunked(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen,aChunkLen:TPasLLMInt32;const aAttnLogitSoftcapping:TPasLLMFloat);
var ChunkStart,LocalLen,TimeIndex,HeadIndex:TPasLLMInt32;
    Score,ScoreMax,ScoreSum,Res:TPasLLMFloat;
begin

 if aAttnLogitSoftcapping>0.0 then begin

  ChunkStart:=0;
  while ChunkStart<aKVLen do begin
   LocalLen:=Min(aChunkLen,aKVLen-ChunkStart);
   for TimeIndex:=0 to LocalLen-1 do begin
    Score:=0.0;
    for HeadIndex:=0 to aHeadDim-1 do begin
     Score:=Score+(aQH^[HeadIndex]*aKH^[((ChunkStart+TimeIndex)*aKVDim)+HeadIndex]);
    end;
    Score:=Score/sqrt(aHeadDim);
    Score:=Tanh(Score/aAttnLogitSoftcapping)*aAttnLogitSoftcapping;
    aAttH^[ChunkStart+TimeIndex]:=Score;
   end;
   inc(ChunkStart,LocalLen);
  end;

  SoftMax(@aAttH^[0],aKVLen);

  for HeadIndex:=0 to aHeadDim-1 do begin
   Res:=0.0;
   ChunkStart:=0;
   while ChunkStart<aKVLen do begin
    LocalLen:=Min(aChunkLen,aKVLen-ChunkStart);
    for TimeIndex:=0 to LocalLen-1 do begin
     Res:=Res+(aAttH^[ChunkStart+TimeIndex]*aVH^[((ChunkStart+TimeIndex)*aKVDim)+HeadIndex]);
    end;
    inc(ChunkStart,LocalLen);
   end;
   aXOut^[HeadIndex]:=Res;
  end;

 end else begin

  // 1) Scores in tiles, track global max
  ScoreMax:=-Infinity;

  ChunkStart:=0;
  while ChunkStart<aKVLen do begin
   LocalLen:=Min(aChunkLen,aKVLen-ChunkStart);
   for TimeIndex:=0 to LocalLen-1 do begin
    Score:=0.0;
    for HeadIndex:=0 to aHeadDim-1 do begin
     Score:=Score+(aQH^[HeadIndex]*aKH^[((ChunkStart+TimeIndex)*aKVDim)+HeadIndex]);
    end;
    aAttH^[ChunkStart+TimeIndex]:=Score;
    if Score>ScoreMax then begin
     ScoreMax:=Score;
    end;
   end;
   inc(ChunkStart,LocalLen);
  end;

  // 2) Softmax
  ScoreSum:=0.0;
  for TimeIndex:=0 to aKVLen-1 do begin
   aAttH^[TimeIndex]:=exp(aAttH^[TimeIndex]-ScoreMax);
   ScoreSum:=ScoreSum+aAttH^[TimeIndex];
  end;
  if ScoreSum<>0.0 then begin
   for TimeIndex:=0 to aKVLen-1 do begin
    aAttH^[TimeIndex]:=aAttH^[TimeIndex]/ScoreSum;
   end;
  end;

  // 3) Mix values in tiles
  for HeadIndex:=0 to aHeadDim-1 do begin
   Res:=0.0;
   ChunkStart:=0;
   while ChunkStart<aKVLen do begin
    LocalLen:=Min(aChunkLen,aKVLen-ChunkStart);
    for TimeIndex:=0 to LocalLen-1 do begin
     Res:=Res+(aAttH^[ChunkStart+TimeIndex]*aVH^[((ChunkStart+TimeIndex)*aKVDim)+HeadIndex]);
    end;
    inc(ChunkStart,LocalLen);
   end;
   aXOut^[HeadIndex]:=Res;
  end;

 end;

end;

procedure AttentionDispatch(const aXOut,aAttH,aQH,aKH,aVH:PPasLLMFloatArray;const aHeadDim,aKVDim,aKVLen:TPasLLMInt32;const aSWAType:TPasLLMSWAType;const aIsSliding:Boolean;const aChunkLen:TPasLLMInt32;const aAttnLogitSoftcapping:TPasLLMFloat);
begin
 if aIsSliding and (aSWAType=TPasLLMSWAType.Chunked) then begin
  AttentionChunked(aXOut,aAttH,aQH,aKH,aVH,aHeadDim,aKVDim,aKVLen,Max(1,aChunkLen),aAttnLogitSoftcapping);
end else begin
  Attention(aXOut,aAttH,aQH,aKH,aVH,aHeadDim,aKVDim,aKVLen,aAttnLogitSoftcapping);
 end;
end;

procedure PascalDoaGEGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
var Index:TPasLLMInt32;
    Value:TPasLLMFloat;
begin
 for Index:=0 to aSize-1 do begin
  Value:=aA^[Index];
  aOut^[Index]:=(0.5*Value*(1.0+(TanH(0.797885*(Value+(0.044715*Value*Value*Value))))))*aB^[Index];
 end;
end;

procedure DoaGEGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
begin
{$if defined(cpuamd64)}
 if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask) then begin
  AMD64DoGEGLU(aOut,aA,aB,aSize);
 end else begin
  PascalDoaGEGLU(aOut,aA,aB,aSize);
 end;
{$elseif defined(cpuaarch64)}
 AArch64DoGEGLU(aOut,aA,aB,aSize);
{$else}
 PascalDoaGEGLU(aOut,aA,aB,aSize);
{$ifend}
end;

procedure PascalDoSwiGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
var Index:TPasLLMInt32;
    Value:TPasLLMFloat;
begin
 for Index:=0 to aSize-1 do begin
  Value:=aA^[Index];
  aOut^[Index]:=(Value/(1.0+exp(-Value)))*aB^[Index];
 end;
end;

procedure DoSwiGLU(const aOut,aA,aB:PPasLLMFloatArray;const aSize:TPasLLMInt32);
begin
{$if defined(cpuamd64)}
 if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask) then begin
  AMD64DoSwiGLU(aOut,aA,aB,aSize);
 end else begin
  PascalDoSwiGLU(aOut,aA,aB,aSize);
 end;
{$elseif defined(cpuaarch64)}
 AArch64DoSwiGLU(aOut,aA,aB,aSize);
{$else}
 PascalDoSwiGLU(aOut,aA,aB,aSize);
{$ifend}
end;

function GELU(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 // Applies the GEGLU activation function to the input value
 // GEGLU is a combination of the Gaussian Error Linear Unit (GELU) and the Gated Linear Unit (GLU) activations
 // It is defined as: GEGLU(x) = x * GELU(x)
 // This function is used to introduce non-linearity in the model
 // The GELU activation is defined as: GELU(x) = 0.5 * x * (1 + tanh(0.797885 * (x + 0.044715 * x^3)))
 result:=0.5*aValue*(1.0+(TanH(0.797885*(aValue+(0.044715*aValue*aValue*aValue))))); // Apply the GELU activation
end;

function SILU(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 // Applies the SwiGLU activation function to the input value
 // SwiGLU is a combination of the Swish and GLU (Gated Linear Unit) activations
 // It is defined as: SwiGLU(x) = x * sigmoid(x)
 // This function is used to introduce non-linearity in the model
 result:=aValue/(1.0+exp(-aValue)); // Apply the Swish activation
end;

function XIELU(const aValue,aAlphaP,aAlphaN,aBeta,aEpsilon:TPasLLMFloat):TPasLLMFloat;
var Value:TPasLLMFloat;
begin
 if aValue>0.0 then begin
  result:=(sqr(aValue)*aAlphaP)+(aValue*aBeta);
 end else begin
  if aEpsilon<aValue then begin
   Value:=aEpsilon;
  end else begin
   Value:=aValue;
  end;
  result:=(((exp(Value)-1.0)-aValue)*aAlphaN)+(aValue*aBeta);
 end;
end;

function RELU(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 // Applies the ReLU (Rectified Linear Unit) activation function to the input value
 // ReLU is defined as: ReLU(x) = max(0, x)
 // This function is used to introduce non-linearity in the model
 if aValue>0.0 then begin
  result:=aValue; // If the input value is positive, return it as is
 end else begin
  result:=0.0; // If the input value is negative or zero, return zero
 end;
end;

function RELU2(const aValue:TPasLLMFloat):TPasLLMFloat;
var ValueSquared:TPasLLMFloat;
begin
 // Applies the ReLU2 activation function to the input value
 // ReLU2 is defined as: ReLU2(x) = max(0, x^2)
 // This function is used to introduce non-linearity in the model
 if aValue>0.0 then begin
  ValueSquared:=aValue*aValue; // Calculate the square of the input value
  if ValueSquared>0.0 then begin
   result:=ValueSquared; // If the squared value is positive, return it
  end else begin
   result:=0.0; // If the squared value is negative or zero, return zero
  end;
 end else begin
  result:=0.0; // If the input value is negative or zero, return zero
 end;
end;

function SWISH(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 // Applies the Swish activation function to the input value
 // Swish is defined as: Swish(x) = x * sigmoid(x)
 // This function is used to introduce non-linearity in the model
 result:=aValue/(1.0+exp(-aValue)); // Apply the Swish activation
end;

function SoftPlus(const aValue:TPasLLMFloat;const aBeta:TPasLLMFloat;const aThreshold:TPasLLMFloat):TPasLLMFloat; 
begin
 if (aValue*aBeta)>aThreshold then begin
  result:=aValue;
 end else begin
  result:=Ln(1.0+Exp(aValue*aBeta))/aBeta;
 end; 
end;

function MISH(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 // Applies the Mish activation function to the input value
 // Mish is defined as: Mish(x) = x * tanh(softplus(x))
 // This function is used to introduce non-linearity in the model
 result:=aValue*Tanh(SoftPlus(aValue)); // Apply the Mish activation
end;

function LINEAR(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 // Applies the Linear activation function to the input value
 // Linear is defined as: Linear(x) = x
 // This function is used to introduce non-linearity in the model
 result:=aValue; // Apply the Linear activation
end;

// Dot product of the Pascal kernels for a weight and activation type pair, nil when there is none
function PascalDotProductFunction(const aWeightDataType,aActivationDataType:TPasLLMTensorDataType):TDotProduct;
begin
 result:=nil;
 case aActivationDataType of
  TPasLLMTensorDataType.Q80:begin
   case aWeightDataType of
    TPasLLMTensorDataType.F8_E5M2:begin
     result:=@PascalDotProductF8E5M2Q80;
    end;
    TPasLLMTensorDataType.Q80:begin
     result:=@PascalDotProductQ80Q80;
    end;
    TPasLLMTensorDataType.Q40:begin
     result:=@PascalDotProductQ40Q80;
    end;
    TPasLLMTensorDataType.Q40NL:begin
     result:=@PascalDotProductQ40NLQ80;
    end;
    TPasLLMTensorDataType.Q41NL:begin
     result:=@PascalDotProductQ41NLQ80;
    end;
    TPasLLMTensorDataType.Q42NL:begin
     result:=@PascalDotProductQ42NLQ80;
    end;
    TPasLLMTensorDataType.Q43NL:begin
     result:=@PascalDotProductQ43NLQ80;
    end;
    TPasLLMTensorDataType.Q3F8:begin
     result:=@PascalDotProductQ3F8Q80;
    end;
    TPasLLMTensorDataType.Q6F16:begin
     result:=@PascalDotProductQ6F16Q80;
    end;
    TPasLLMTensorDataType.Q7F8:begin
     result:=@PascalDotProductQ7F8Q80;
    end;
    TPasLLMTensorDataType.BF16:begin
     result:=@PascalDotProductBF16Q80;
    end;
    TPasLLMTensorDataType.F16:begin
     result:=@PascalDotProductF16Q80;
    end;
    TPasLLMTensorDataType.F32:begin
     result:=@PascalDotProductF32Q80;
    end;
    else begin
    end;
   end;
  end;
  TPasLLMTensorDataType.F8_E5M2:begin
   case aWeightDataType of
    TPasLLMTensorDataType.Q3F8:begin
     result:=@PascalDotProductQ3F8F8E5M2;
    end;
    TPasLLMTensorDataType.F8_E5M2:begin
     result:=@PascalDotProductF8E5M2F8E5M2;
    end;
    else begin
    end;
   end;
  end;
  else begin
  end;
 end;
end;

{ TPasLLMBackendCPU }

constructor TPasLLMBackendCPU.Create(const aPasMPInstance:TPasMP;const aUseAssembler:Boolean);
begin
 inherited Create;
 Name:='CPU';
 fPasMPInstance:=aPasMPInstance;
 fUseAssembler:=aUseAssembler;
 fAttentionScores:=nil;
 fRoPECache:=nil;
end;

destructor TPasLLMBackendCPU.Destroy;
begin
 fAttentionScores:=nil;
 fRoPECache:=nil;
 inherited Destroy;
end;

function TPasLLMBackendCPU.Supports(const aTensor:TPasLLMGraphTensor):Boolean;
begin
 result:=true;
end;

// Runs a loop over aCount items in blocks of aGranularity on the worker threads, or directly
procedure TPasLLMBackendCPU.RunParallel(const aJob:pointer;const aCount,aGranularity:TPasLLMSizeInt;const aMethod:TPasMPParallelForMethod);
begin
 if aCount>0 then begin
  if assigned(fPasMPInstance) and (aCount>1) and (aGranularity<aCount) then begin
   fPasMPInstance.Invoke(
    fPasMPInstance.ParallelFor(
     aJob,
     0,
     aCount-1,
     aMethod,
     aGranularity,
     PasMPDefaultDepth,
     nil,
     0,
     0,
     0,
     true
    )
   );
  end else begin
   aMethod(nil,0,aJob,0,aCount-1);
  end;
 end;
end;

// Block size for loops over heads: an even share per worker thread, capped
function TPasLLMBackendCPU.HeadGranularity(const aCount,aLimit:TPasLLMSizeInt):TPasLLMSizeInt;
var CountThreads:TPasLLMSizeInt;
begin
 if assigned(fPasMPInstance) then begin
  CountThreads:=Max(fPasMPInstance.CountJobWorkerThreads,1);
 end else begin
  CountThreads:=1;
 end;
 result:=Min(Max(aCount div CountThreads,1),aLimit);
end;

procedure TPasLLMBackendCPU.MatMulParallelForMethod(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMBackendCPUJob;
    Index,RowSize:TPasLLMSizeInt;
    DotProduct:TDotProduct;
begin
 Job:=aData;
 DotProduct:=nil;
 if not fUseAssembler then begin
  DotProduct:=PascalDotProductFunction(Job^.Weight.DataType,Job^.Activations.DataType);
 end;
 if assigned(DotProduct) then begin
  RowSize:=TPasLLMGraph.RowBytes(Job^.Weight.DataType,Job^.CountInputs);
  for Index:=aFromIndex to aToIndex do begin
   Job^.Output^[Index]:=DotProduct(@PPasLLMUInt8Array(Job^.Weight.Values)^[Index*RowSize],Job^.Activations.Values,Job^.CountInputs);
  end;
 end else begin
  QuantizedMatMul(Job^.Output,Job^.Activations,Job^.Weight,Job^.CountInputs,aFromIndex,aToIndex);
 end;
end;

type TPasLLMBlockColumns=array[0..15] of TPasLLMSizeInt;
     TPasLLMBlockActivation=packed record
      Values:array[0..31] of TPasLLMInt8;
      Scale:TPasLLMFloat;
     end;
     TPasLLMBlockActivations=array of TPasLLMBlockActivation;
     TPasLLMBlockLayout=record
      Groups:TPasLLMInt32;
      Columns:TPasLLMInt32;
      WeightBytes:TPasLLMInt32;
      Nonlinear:TPasLLMInt32;
      Levels:pointer;
     end;
     TPasLLMBlockMatMulJob=record
      Tensor:TPasLLMGraphTensor;
      Weight:TPasLLMTensor;
      CountInputs:TPasLLMSizeInt;
      BlockCount:TPasLLMSizeInt;
      BlockColumns:TPasLLMBlockColumns;
      BlockActivations:TPasLLMBlockActivations;
      BlockLayout:TPasLLMBlockLayout;
     end;
     PPasLLMBlockMatMulJob=^TPasLLMBlockMatMulJob;

{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
// One register holds the decoded group of a weight row while all columns use its integer levels and scale.
procedure BlockRowAVX2(const aWeight,aInputs,aSums,aLayout:pointer); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const One:TPasLLMUInt16=1;
      Nibbles:TPasLLMUInt8=15;
      InverseScale:TPasLLMFloat=Q40NLInverseScale;
      NineNibbles:array[0..3] of TPasLLMUInt64=($0f0f0f0f0f0f0f0f,$0f0f0f0f0f0f0f0f,$0f0f0f0f0f0f0f0f,$0f0f0f0f0f0f0f0f);
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 sub rsp,72
 vmovups dqword ptr [rsp],xmm6
 vmovups dqword ptr [rsp+16],xmm7
 vmovups dqword ptr [rsp+32],xmm8
 vmovups dqword ptr [rsp+48],xmm9
 vpbroadcastw ymm6,word ptr [rip+One]
 vpbroadcastb ymm7,byte ptr [rip+Nibbles]
 mov r10,[r9+16]
 test r10,r10
 jz @Start
 vbroadcasti128 ymm8,dqword ptr [r10]
@Start:
 mov r11d,[r9]
 cmp dword ptr [r9+4],9
 jne @Group
 cmp dword ptr [r9+12],0
 je @Group

 // Keep the nine accumulators of a verification pass live for the complete nonlinear weight row.
 sub rsp,128
 vmovups dqword ptr [rsp+0],xmm10
 vmovups dqword ptr [rsp+16],xmm11
 vmovups dqword ptr [rsp+32],xmm12
 vmovups dqword ptr [rsp+48],xmm13
 vmovups dqword ptr [rsp+64],xmm14
 vmovups dqword ptr [rsp+80],xmm15
 vmovdqa ymm5,ymm6
 vmovdqa ymm6,ymm8
 vxorps ymm7,ymm7,ymm7
 vxorps ymm8,ymm8,ymm8
 vxorps ymm9,ymm9,ymm9
 vxorps ymm10,ymm10,ymm10
 vxorps ymm11,ymm11,ymm11
 vxorps ymm12,ymm12,ymm12
 vxorps ymm13,ymm13,ymm13
 vxorps ymm14,ymm14,ymm14
 vxorps ymm15,ymm15,ymm15
@NineGroups:
 vmovdqu xmm0,dqword ptr [rcx]
 vpsrlw xmm1,xmm0,4
 vpunpckhbw xmm2,xmm0,xmm1
 vpunpcklbw xmm0,xmm0,xmm1
 vinserti128 ymm0,ymm0,xmm2,1
 vpand ymm0,ymm0,yword ptr [rip+NineNibbles]
 vpshufb ymm0,ymm6,ymm0
 vpsignb ymm1,ymm0,ymm0
 vpxor xmm2,xmm2,xmm2
 vpinsrw xmm2,xmm2,word ptr [rcx+16],0
 vcvtph2ps xmm2,xmm2
 vbroadcastss ymm4,xmm2
 vmulps ymm4,ymm4,yword ptr [rdx+288]
 vbroadcastss ymm3,dword ptr [rip+InverseScale]
 vmulps ymm4,ymm4,ymm3
 vmovups yword ptr [rsp+96],ymm4

 vmovdqu ymm3,yword ptr [rdx+0]
 vpsignb ymm3,ymm3,ymm0
 vpmaddubsw ymm3,ymm1,ymm3
 vpmaddwd ymm3,ymm3,ymm5
 vcvtdq2ps ymm3,ymm3
 vbroadcastss ymm4,dword ptr [rsp+96]
 vfmadd231ps ymm7,ymm3,ymm4

 vmovdqu ymm3,yword ptr [rdx+32]
 vpsignb ymm3,ymm3,ymm0
 vpmaddubsw ymm3,ymm1,ymm3
 vpmaddwd ymm3,ymm3,ymm5
 vcvtdq2ps ymm3,ymm3
 vbroadcastss ymm4,dword ptr [rsp+100]
 vfmadd231ps ymm8,ymm3,ymm4

 vmovdqu ymm3,yword ptr [rdx+64]
 vpsignb ymm3,ymm3,ymm0
 vpmaddubsw ymm3,ymm1,ymm3
 vpmaddwd ymm3,ymm3,ymm5
 vcvtdq2ps ymm3,ymm3
 vbroadcastss ymm4,dword ptr [rsp+104]
 vfmadd231ps ymm9,ymm3,ymm4

 vmovdqu ymm3,yword ptr [rdx+96]
 vpsignb ymm3,ymm3,ymm0
 vpmaddubsw ymm3,ymm1,ymm3
 vpmaddwd ymm3,ymm3,ymm5
 vcvtdq2ps ymm3,ymm3
 vbroadcastss ymm4,dword ptr [rsp+108]
 vfmadd231ps ymm10,ymm3,ymm4

 vmovdqu ymm3,yword ptr [rdx+128]
 vpsignb ymm3,ymm3,ymm0
 vpmaddubsw ymm3,ymm1,ymm3
 vpmaddwd ymm3,ymm3,ymm5
 vcvtdq2ps ymm3,ymm3
 vbroadcastss ymm4,dword ptr [rsp+112]
 vfmadd231ps ymm11,ymm3,ymm4

 vmovdqu ymm3,yword ptr [rdx+160]
 vpsignb ymm3,ymm3,ymm0
 vpmaddubsw ymm3,ymm1,ymm3
 vpmaddwd ymm3,ymm3,ymm5
 vcvtdq2ps ymm3,ymm3
 vbroadcastss ymm4,dword ptr [rsp+116]
 vfmadd231ps ymm12,ymm3,ymm4

 vmovdqu ymm3,yword ptr [rdx+192]
 vpsignb ymm3,ymm3,ymm0
 vpmaddubsw ymm3,ymm1,ymm3
 vpmaddwd ymm3,ymm3,ymm5
 vcvtdq2ps ymm3,ymm3
 vbroadcastss ymm4,dword ptr [rsp+120]
 vfmadd231ps ymm13,ymm3,ymm4

 vmovdqu ymm3,yword ptr [rdx+224]
 vpsignb ymm3,ymm3,ymm0
 vpmaddubsw ymm3,ymm1,ymm3
 vpmaddwd ymm3,ymm3,ymm5
 vcvtdq2ps ymm3,ymm3
 vbroadcastss ymm4,dword ptr [rsp+124]
 vfmadd231ps ymm14,ymm3,ymm4

 vmovdqu ymm3,yword ptr [rdx+256]
 vpsignb ymm3,ymm3,ymm0
 vpmaddubsw ymm3,ymm1,ymm3
 vpmaddwd ymm3,ymm3,ymm5
 vcvtdq2ps ymm3,ymm3
 vmulss xmm4,xmm2,dword ptr [rdx+320]
 vmulss xmm4,xmm4,dword ptr [rip+InverseScale]
 vbroadcastss ymm4,xmm4
 vfmadd231ps ymm15,ymm3,ymm4
 add rcx,18
 add rdx,324
 dec r11d
 jnz @NineGroups
 vmovups yword ptr [r8+0],ymm7
 vmovups yword ptr [r8+32],ymm8
 vmovups yword ptr [r8+64],ymm9
 vmovups yword ptr [r8+96],ymm10
 vmovups yword ptr [r8+128],ymm11
 vmovups yword ptr [r8+160],ymm12
 vmovups yword ptr [r8+192],ymm13
 vmovups yword ptr [r8+224],ymm14
 vmovups yword ptr [r8+256],ymm15
 vmovups xmm10,dqword ptr [rsp+0]
 vmovups xmm11,dqword ptr [rsp+16]
 vmovups xmm12,dqword ptr [rsp+32]
 vmovups xmm13,dqword ptr [rsp+48]
 vmovups xmm14,dqword ptr [rsp+64]
 vmovups xmm15,dqword ptr [rsp+80]
 add rsp,128
 jmp @ReduceRow

@Group:
 mov r10d,[r9+8]
 cmp r10d,34
 je @Bytes
 vmovdqu xmm0,dqword ptr [rcx]
 vpsrlw xmm1,xmm0,4
 vpunpckhbw xmm2,xmm0,xmm1
 vpunpcklbw xmm0,xmm0,xmm1
 vinserti128 ymm0,ymm0,xmm2,1
 vpand ymm0,ymm0,ymm7
 vpshufb ymm0,ymm8,ymm0
 jmp @Scale
@Bytes:
 vmovdqu ymm0,yword ptr [rcx]
@Scale:
 vpsignb ymm9,ymm0,ymm0
 vpxor xmm1,xmm1,xmm1
 vpinsrw xmm1,xmm1,word ptr [rcx+r10-2],0
 vcvtph2ps xmm1,xmm1
 add rcx,r10
 xor eax,eax
 mov r10d,[r9+4]
@Column:
 vmovdqu ymm2,yword ptr [rdx]
 cmp dword ptr [r9+8],34
 je @SignedBytes
 vpsignb ymm2,ymm2,ymm0
 vpmaddubsw ymm2,ymm9,ymm2
 jmp @Product
@SignedBytes:
 vpsignb ymm3,ymm2,ymm2
 vpsignb ymm2,ymm0,ymm2
 vpmaddubsw ymm2,ymm3,ymm2
@Product:
 vpmaddwd ymm2,ymm2,ymm6
 vcvtdq2ps ymm2,ymm2
 vmulss xmm3,xmm1,dword ptr [rdx+32]
 cmp dword ptr [r9+12],0
 je @Sum
 vmulss xmm3,xmm3,dword ptr [rip+InverseScale]
@Sum:
 vbroadcastss ymm3,xmm3
 vfmadd213ps ymm2,ymm3,yword ptr [r8+rax]
 vmovups yword ptr [r8+rax],ymm2
 add rdx,36
 add eax,32
 dec r10d
 jnz @Column
 dec r11d
 jnz @Group

 // Reduce the eight lanes in the same order used by each scalar-column assembler kernel.
@ReduceRow:
 mov r10d,[r9+4]
 xor eax,eax
@Reduce:
 vmovups ymm0,yword ptr [r8+rax]
 vextractf128 xmm1,ymm0,1
 vaddps xmm0,xmm0,xmm1
 cmp dword ptr [r9+8],34
 je @Pairs
 vshufpd xmm1,xmm0,xmm0,1
 vaddps xmm0,xmm0,xmm1
 vmovshdup xmm1,xmm0
 vaddss xmm0,xmm0,xmm1
 jmp @Store
@Pairs:
 vhaddps xmm0,xmm0,xmm0
 vhaddps xmm0,xmm0,xmm0
@Store:
 vmovss dword ptr [r8+rax],xmm0
 add eax,32
 dec r10d
 jnz @Reduce
 vmovups xmm6,dqword ptr [rsp]
 vmovups xmm7,dqword ptr [rsp+16]
 vmovups xmm8,dqword ptr [rsp+32]
 vmovups xmm9,dqword ptr [rsp+48]
 add rsp,72
 vzeroupper
end;
{$ifend}

// Stage one packed row per worker and apply it to every selected activation column.
procedure TPasLLMBackendCPU.MatMulBlockRows(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                           const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMBlockMatMulJob;
    DotProduct:TDotProduct;
    Inputs:array[0..15] of pointer;
    Outputs:array[0..15] of PPasLLMFloatArray;
    Source:TPasLLMGraphTensor;
    PackedRow:TPasLLMUInt8DynamicArray;
    Row,Column,RowBytes:TPasLLMSizeInt;
    {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
    Sums:array[0..15,0..7] of TPasLLMFloat;
    {$ifend}
begin

 Job:=aData;
 Source:=Job^.Tensor.Sources[1];
 RowBytes:=TPasLLMGraph.RowBytes(Job^.Weight.DataType,Job^.CountInputs);
 if fUseAssembler then begin
  DotProduct:=TensorDataTypeDotProductMatrix[Source.DataType,Job^.Weight.DataType];
 end else begin
  DotProduct:=PascalDotProductFunction(Job^.Weight.DataType,Source.DataType);
 end;
 FillChar(Inputs,sizeOf(Inputs),#0);
 FillChar(Outputs,sizeOf(Outputs),#0);
 for Column:=0 to Job^.BlockCount-1 do begin
  Inputs[Column]:=Source.RowPointer(Job^.BlockColumns[Column],0,0);
  Outputs[Column]:=Job^.Tensor.RowPointer(Job^.BlockColumns[Column],0,0);
 end;

 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 if Job^.BlockLayout.Groups>0 then begin
  for Row:=aFromIndex to aToIndex do begin
   FillChar(Sums,Job^.BlockCount*sizeOf(Sums[0]),#0);
   BlockRowAVX2(@PPasLLMUInt8Array(Job^.Weight.Values)^[Row*RowBytes],pointer(Job^.BlockActivations),@Sums,@Job^.BlockLayout);
   for Column:=0 to Job^.BlockCount-1 do begin
    Outputs[Column]^[Row]:=Sums[Column,0];
   end;
  end;
  exit;
 end;
 {$ifend}

 // The scratch row stays local to the worker, including for expert projections with disjoint output columns.
 SetLength(PackedRow,RowBytes);
 for Row:=aFromIndex to aToIndex do begin
  Move(PPasLLMUInt8Array(Job^.Weight.Values)^[Row*RowBytes],PackedRow[0],RowBytes);
  for Column:=0 to Job^.BlockCount-1 do begin
   Outputs[Column]^[Row]:=DotProduct(pointer(PackedRow),Inputs[Column],Job^.CountInputs);
  end;
 end;

end;

procedure TPasLLMBackendCPU.RMSNormParallelForMethod(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMBackendCPUJob;
    Row,Count:TPasLLMSizeInt;
    Tensor,Weights:TPasLLMGraphTensor;
    Epsilon:TPasLLMFloat;
begin
 Job:=aData;
 Tensor:=Job^.Tensor;
 Weights:=Tensor.Sources[1];
 Count:=Tensor.Counts[0];
 Epsilon:=Tensor.FloatParameters[0];
 for Row:=aFromIndex to aToIndex do begin
  if assigned(Weights) then begin
   if fUseAssembler then begin
    RMSNorm(Tensor.RowPointerAt(Row),Tensor.Sources[0].RowPointerAt(Row),Weights.Data,Count,Epsilon);
   end else begin
    PascalRMSNorm(Tensor.RowPointerAt(Row),Tensor.Sources[0].RowPointerAt(Row),Weights.Data,Count,Epsilon);
   end;
  end else begin
   if fUseAssembler then begin
    RMSNormNoWeights(Tensor.RowPointerAt(Row),Tensor.Sources[0].RowPointerAt(Row),Count,Epsilon);
   end else begin
    PascalRMSNormNoWeights(Tensor.RowPointerAt(Row),Tensor.Sources[0].RowPointerAt(Row),Count,Epsilon);
   end;
  end;
 end;
end;

procedure TPasLLMBackendCPU.RoPEParallelForMethod(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMBackendCPUJob;
    HeadIndex,HeadDim:TPasLLMSizeInt;
    Tensor,Source:TPasLLMGraphTensor;
    Head:PPasLLMFloatArray;
begin
 Job:=aData;
 Tensor:=Job^.Tensor;
 Source:=Tensor.Sources[0];
 HeadDim:=Tensor.Counts[0];
 for HeadIndex:=aFromIndex to aToIndex do begin
  Head:=Tensor.RowPointer(HeadIndex,Job^.Column,0);
  if Pointer(Head)<>Source.RowPointer(HeadIndex,Job^.Column,0) then begin
   Move(Source.RowPointer(HeadIndex,Job^.Column,0)^,Head^,HeadDim*SizeOf(TPasLLMFloat));
  end;
  CachedRoPESingleHead(Head,
                       Job^.RoPECache,
                       HeadDim,
                       Tensor.IntegerParameters[PasLLMGraphRoPERotaryDim],
                       Tensor.IntegerParameters[PasLLMGraphRoPENonInterleaved]<>0);
 end;
end;

procedure TPasLLMBackendCPU.AttentionParallelForMethod(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMBackendCPUJob;
    HeadIndex,HeadDim,KVDim,KVMul,MaximumSequenceLength:TPasLLMSizeInt;
    Tensor:TPasLLMGraphTensor;
    Output:PPasLLMFloatArray;
begin
 Job:=aData;
 Tensor:=Job^.Tensor;
 HeadDim:=Tensor.IntegerParameters[PasLLMGraphAttentionHeadDim];
 KVDim:=HeadDim*Tensor.IntegerParameters[PasLLMGraphAttentionCountKeyValueHeads];
 KVMul:=Tensor.IntegerParameters[PasLLMGraphAttentionCountQueryHeads] div Tensor.IntegerParameters[PasLLMGraphAttentionCountKeyValueHeads];
 MaximumSequenceLength:=Tensor.IntegerParameters[PasLLMGraphAttentionMaximumSequenceLength];
 Output:=Tensor.RowPointer(Job^.Column,0,0);
 for HeadIndex:=aFromIndex to aToIndex do begin
  // The Pascal kernel where the dispatcher would pick an assembler one, for the compare mode
  if (not fUseAssembler) and
     (Tensor.FloatParameters[0]<=0.0) and
     not (Job^.IsSliding and (Tensor.IntegerParameters[PasLLMGraphAttentionSWAType]=ord(TPasLLMSWAType.Chunked))) then begin
   PascalAttention(@Output^[HeadIndex*HeadDim],
                   @Job^.Scores^[HeadIndex*MaximumSequenceLength],
                   @Job^.Queries^[HeadIndex*HeadDim],
                   @Job^.KeyBase^[(HeadIndex div KVMul)*HeadDim],
                   @Job^.ValueBase^[(HeadIndex div KVMul)*HeadDim],
                   HeadDim,
                   KVDim,
                   Job^.KVLen);
   continue;
  end;
  AttentionDispatch(@Output^[HeadIndex*HeadDim],
                    @Job^.Scores^[HeadIndex*MaximumSequenceLength],
                    @Job^.Queries^[HeadIndex*HeadDim],
                    @Job^.KeyBase^[(HeadIndex div KVMul)*HeadDim],
                    @Job^.ValueBase^[(HeadIndex div KVMul)*HeadDim],
                    HeadDim,
                    KVDim,
                    Job^.KVLen,
                    TPasLLMSWAType(Tensor.IntegerParameters[PasLLMGraphAttentionSWAType]),
                    Job^.IsSliding,
                    Job^.ChunkLength,
                    Tensor.FloatParameters[0]);
 end;
end;

procedure TPasLLMBackendCPU.ComputeFill(const aTensor:TPasLLMGraphTensor);
var Index,Count:TPasLLMSizeInt;
    Values:PPasLLMFloatArray;
    Value:TPasLLMFloat;
begin
 Values:=aTensor.Data;
 Count:=aTensor.CountElements;
 Value:=aTensor.FloatParameters[0];
 if Value=0.0 then begin
  FillChar(Values^,Count*SizeOf(TPasLLMFloat),#0);
 end else begin
  for Index:=0 to Count-1 do begin
   Values^[Index]:=Value;
  end;
 end;
end;

procedure TPasLLMBackendCPU.ComputeGetRows(const aTensor:TPasLLMGraphTensor);
var Column,Token:TPasLLMSizeInt;
    Table,Tokens:TPasLLMGraphTensor;
begin
 Table:=aTensor.Sources[0];
 Tokens:=aTensor.Sources[1];
 for Column:=0 to aTensor.Counts[1]-1 do begin
  Token:=PPasLLMInt32Array(Tokens.Data)^[Column];
  Move(PPasLLMUInt8Array(Table.Data)^[Token*Table.Strides[1]],aTensor.RowPointer(Column,0,0)^,aTensor.RowSize);
 end;
end;

procedure TPasLLMBackendCPU.ComputeQuantize(const aTensor:TPasLLMGraphTensor);
var Row:TPasLLMSizeInt;
    Source:TPasLLMGraphTensor;
    Destination:TPasLLMTensor;
begin
 Source:=aTensor.Sources[0];
 for Row:=0 to aTensor.CountRows-1 do begin
  Destination:=TPasLLMTensor.Create(aTensor.RowPointerAt(Row),aTensor.DataType,[aTensor.Counts[0]]);
  try
   Destination.Quantize(Source.RowPointerAt(Row),aTensor.Counts[0]);
  finally
   FreeAndNil(Destination);
  end;
 end;
end;

// Pack the Q80 columns group first so each worker can consume them sequentially.
procedure PrepareBlockInputs(var aJob:TPasLLMBlockMatMulJob;const aSource:TPasLLMGraphTensor;const aAssembler:boolean);
{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
const Features=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_FMA3_Mask) or PasLLMCPUFeatures_X86_F16C_Mask;
      Linear:array[0..15] of TPasLLMInt8=(-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7);
var Column,GroupIndex:TPasLLMSizeInt;
    Input:PPasLLMUInt8Array;
    Activation:^TPasLLMBlockActivation;
    GroupData:PPasLLMUInt8Array;
{$ifend}
begin

 aJob.BlockLayout.Groups:=0;
 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 if (not aAssembler) or ((PasLLMCPUFeatures and Features)<>Features) or
    (aSource.DataType<>TPasLLMTensorDataType.Q80) or (aJob.CountInputs<32) then begin
  exit;
 end;
 aJob.BlockLayout.Nonlinear:=0;
 case aJob.Weight.DataType of
  TPasLLMTensorDataType.Q80:begin
   aJob.BlockLayout.Levels:=nil;
  end;
  TPasLLMTensorDataType.Q40:begin
   aJob.BlockLayout.Levels:=@Linear;
  end;
  TPasLLMTensorDataType.Q40NL:begin
   aJob.BlockLayout.Levels:=@Q40NLLookUpTable;
   aJob.BlockLayout.Nonlinear:=1;
  end;
  TPasLLMTensorDataType.Q41NL:begin
   aJob.BlockLayout.Levels:=@Q41NLLookUpTable;
   aJob.BlockLayout.Nonlinear:=1;
  end;
  else begin
   exit;
  end;
 end;

 aJob.BlockLayout.WeightBytes:=PasLLMTensorDataTypes[aJob.Weight.DataType].GroupBytes;
 aJob.BlockLayout.Groups:=aJob.CountInputs div 32;
 aJob.BlockLayout.Columns:=aJob.BlockCount;
 SetLength(aJob.BlockActivations,aJob.BlockLayout.Groups*aJob.BlockCount);
 for Column:=0 to aJob.BlockCount-1 do begin
  Input:=aSource.RowPointer(aJob.BlockColumns[Column],0,0);
  for GroupIndex:=0 to aJob.BlockLayout.Groups-1 do begin
   if (aJob.BlockCount=9) and (aJob.BlockLayout.Nonlinear<>0) then begin
    // Keep eight adjacent scales available to one vector operation in the nine-column kernel.
    GroupData:=pointer(@aJob.BlockActivations[GroupIndex*9]);
    Move(Input^[0],GroupData^[Column*32],32);
    PPasLLMFloat(@GroupData^[288+(Column*4)])^:=ConvertFloat16ToFloat32(PPasLLMUInt16(@Input^[32])^);
   end else begin
    Activation:=@aJob.BlockActivations[(GroupIndex*aJob.BlockCount)+Column];
    Move(Input^[0],Activation^.Values,32);
    Activation^.Scale:=ConvertFloat16ToFloat32(PPasLLMUInt16(@Input^[32])^);
   end;
   Input:=@Input^[34];
  end;
 end;
 {$ifend}

end;

procedure TPasLLMBackendCPU.ComputeShortMatMul(const aTensor:TPasLLMGraphTensor;const aGranularity:TPasLLMSizeInt);
var Job:TPasLLMBlockMatMulJob;
    WeightTensor,Activations:TPasLLMGraphTensor;
    Selected:PPasLLMFloatArray;
    Experts:TPasLLMBlockColumns;
    CountOutputs,Column,Other,Expert:TPasLLMSizeInt;
begin

 WeightTensor:=aTensor.Sources[0];
 Activations:=aTensor.Sources[1];
 CountOutputs:=aTensor.Counts[0];
 Job.Tensor:=aTensor;
 Job.CountInputs:=WeightTensor.Counts[0];

 // Classify the columns once. An inactive expert contributes a zero vector.
 FillChar(Experts,SizeOf(Experts),#0);
 for Column:=0 to aTensor.Counts[1]-1 do begin
  if aTensor.Operation=TPasLLMGraphOperation.MatMulExpert then begin
   Selected:=aTensor.Sources[2].RowPointer(aTensor.IntegerParameters[0],Column,0);
   if abs(Selected^[1])>0.0 then begin
    Experts[Column]:=round(Selected^[0]);
   end else begin
    Experts[Column]:=-1;
    FillChar(aTensor.RowPointer(Column,0,0)^,CountOutputs*SizeOf(TPasLLMFloat),#0);
   end;
  end;
 end;

 // Each distinct expert matrix is visited once for the columns that actually selected it.
 for Column:=0 to aTensor.Counts[1]-1 do begin
  Expert:=Experts[Column];
  if Expert>=0 then begin
   Job.Weight:=WeightTensor.Weight;
   if aTensor.Operation=TPasLLMGraphOperation.MatMulExpert then begin
    Job.Weight:=WeightTensor.Experts[Expert];
   end;
   Job.BlockCount:=0;
   for Other:=Column to aTensor.Counts[1]-1 do begin
    if Experts[Other]=Expert then begin
     Job.BlockColumns[Job.BlockCount]:=Other;
     inc(Job.BlockCount);
     Experts[Other]:=-1;
    end;
   end;
   PrepareBlockInputs(Job,Activations,fUseAssembler);
   RunParallel(@Job,CountOutputs,aGranularity,MatMulBlockRows);
  end;
 end;

end;

procedure TPasLLMBackendCPU.ComputeMatMul(const aTensor:TPasLLMGraphTensor);
var Column,CountOutputs,CountInputs,DesiredChunks,CountTotalValues,ValuesPerChunk,Granularity:TPasLLMSizeInt;
    Job:TPasLLMBackendCPUJob;
    WeightTensor,Activations,Selection:TPasLLMGraphTensor;
    Selected:PPasLLMFloatArray;
begin

 WeightTensor:=aTensor.Sources[0];
 Activations:=aTensor.Sources[1];
 CountInputs:=WeightTensor.Counts[0];
 CountOutputs:=aTensor.Counts[0];

 // Rows are split into one block per worker thread, in whole rows
 if assigned(fPasMPInstance) and (CountOutputs>1) then begin
  DesiredChunks:=Min(Max(1,fPasMPInstance.CountJobWorkerThreads),CountOutputs);
  CountTotalValues:=CountOutputs*CountInputs;
  ValuesPerChunk:=(CountTotalValues+(DesiredChunks-1)) div DesiredChunks;
  Granularity:=(ValuesPerChunk+(CountInputs-1)) div CountInputs;
  Granularity:=Min(Max(Granularity,1),CountOutputs);
 end else begin
  Granularity:=CountOutputs;
 end;

 Job.Tensor:=aTensor;
 Job.CountInputs:=CountInputs;
 if ((aTensor.Counts[1]>=2) and (aTensor.Counts[1]<=16)) and
    assigned(TensorDataTypeDotProductMatrix[Activations.DataType,WeightTensor.DataType]) then begin
  ComputeShortMatMul(aTensor,Granularity);
  exit;
 end;

 for Column:=0 to aTensor.Counts[1]-1 do begin

  Job.Column:=Column;
  Job.Output:=aTensor.RowPointer(Column,0,0);

  // The weight of an expert column comes from the selection, an expert without weight contributes nothing
  if aTensor.Operation=TPasLLMGraphOperation.MatMulExpert then begin
   Selection:=aTensor.Sources[2];
   Selected:=Selection.RowPointer(aTensor.IntegerParameters[0],Column,0);
   if not (abs(Selected^[1])>0.0) then begin
    FillChar(Job.Output^,CountOutputs*SizeOf(TPasLLMFloat),#0);
    continue;
   end;
   Job.Weight:=WeightTensor.Experts[round(Selected^[0])];
  end else begin
   Job.Weight:=WeightTensor.Weight;
  end;

  Job.Activations:=TPasLLMTensor.Create(Activations.RowPointer(Column,0,0),Activations.DataType,[CountInputs]);
  try
   RunParallel(@Job,CountOutputs,Granularity,MatMulParallelForMethod);
  finally
   FreeAndNil(Job.Activations);
  end;

 end;

end;

procedure TPasLLMBackendCPU.ComputeAdd(const aTensor:TPasLLMGraphTensor);
var Row,Count:TPasLLMSizeInt;
    A,B:TPasLLMGraphTensor;
    Output,InputA,InputB:PPasLLMFloatArray;
    Scale:TPasLLMFloat;
begin
 A:=aTensor.Sources[0];
 B:=aTensor.Sources[1];
 Count:=aTensor.Counts[0];
 for Row:=0 to aTensor.CountRows-1 do begin

  Output:=aTensor.RowPointerAt(Row);
  InputA:=A.RowPointerAt(Row);
  if B.CountRows=1 then begin
   InputB:=B.RowPointerAt(0);
  end else begin
   InputB:=B.RowPointerAt(Row);
  end;
  if Output<>InputA then begin
   Move(InputA^,Output^,Count*SizeOf(TPasLLMFloat));
  end;

  // Plain sum, sum with a constant factor, or sum with the weight of an expert
  if aTensor.Operation=TPasLLMGraphOperation.AddExpertScaled then begin
   Scale:=PPasLLMFloatArray(aTensor.Sources[2].RowPointer(aTensor.IntegerParameters[0],Row,0))^[1];
   if abs(Scale)>0.0 then begin
    if fUseAssembler then begin
     AddFloatsWithFactor(Output,InputB,Count,Scale);
    end else begin
     PascalAddFloatsWithFactor(Output,InputB,Count,Scale);
    end;
   end;
  end else if aTensor.IntegerParameters[0]<>0 then begin
   Scale:=aTensor.FloatParameters[0];
   if fUseAssembler then begin
    AddFloatsWithFactor(Output,InputB,Count,Scale);
   end else begin
    PascalAddFloatsWithFactor(Output,InputB,Count,Scale);
   end;
  end else begin
   if fUseAssembler then begin
    AddFloats(Output,InputB,Count);
   end else begin
    PascalAddFloats(Output,InputB,Count);
   end;
  end;

 end;
end;

procedure TPasLLMBackendCPU.ComputeScale(const aTensor:TPasLLMGraphTensor);
var Row,Index,Count:TPasLLMSizeInt;
    Output,Input:PPasLLMFloatArray;
    Factor:TPasLLMFloat;
begin
 Count:=aTensor.Counts[0];
 Factor:=aTensor.FloatParameters[0];
 for Row:=0 to aTensor.CountRows-1 do begin
  Output:=aTensor.RowPointerAt(Row);
  Input:=aTensor.Sources[0].RowPointerAt(Row);
  for Index:=0 to Count-1 do begin
   Output^[Index]:=Input^[Index]*Factor;
  end;
 end;
end;

procedure TPasLLMBackendCPU.ComputeClip(const aTensor:TPasLLMGraphTensor);
var Row,Count:TPasLLMSizeInt;
    Output,Input:PPasLLMFloatArray;
    Limit:TPasLLMFloat;
begin
 Count:=aTensor.Counts[0];
 Limit:=aTensor.FloatParameters[0];
 for Row:=0 to aTensor.CountRows-1 do begin
  Output:=aTensor.RowPointerAt(Row);
  Input:=aTensor.Sources[0].RowPointerAt(Row);
  if Output<>Input then begin
   Move(Input^,Output^,Count*SizeOf(TPasLLMFloat));
  end;
  if fUseAssembler then begin
   ClipFloats(Output,Count,Limit);
  end else begin
   PascalClipFloats(Output,Count,-Limit,Limit);
  end;
 end;
end;

procedure TPasLLMBackendCPU.ComputeRMSNorm(const aTensor:TPasLLMGraphTensor);
var Job:TPasLLMBackendCPUJob;
begin
 Job.Tensor:=aTensor;
 RunParallel(@Job,aTensor.CountRows,HeadGranularity(aTensor.CountRows,256),RMSNormParallelForMethod);
end;

procedure TPasLLMBackendCPU.ComputeRoPE(const aTensor:TPasLLMGraphTensor);
var Column,HeadDim:TPasLLMSizeInt;
    Job:TPasLLMBackendCPUJob;
begin
 HeadDim:=aTensor.Counts[0];
 if length(fRoPECache)<HeadDim then begin
  SetLength(fRoPECache,HeadDim);
 end;

 // Prepare the rotary cache for each input column.
 Job.Tensor:=aTensor;
 Job.RoPECache:=Pointer(@fRoPECache[0]);
 for Column:=0 to aTensor.Counts[2]-1 do begin
  Job.Column:=Column;
  CachedRoPEPrepare(Job.RoPECache,
                    HeadDim,
                    aTensor.IntegerParameters[PasLLMGraphRoPEPosition]+Column,
                    aTensor.FloatParameters[0],
                    aTensor.IntegerParameters[PasLLMGraphRoPERotaryDim]);
  RunParallel(@Job,aTensor.Counts[1],HeadGranularity(aTensor.Counts[1],256),RoPEParallelForMethod);
 end;
end;

procedure TPasLLMBackendCPU.ComputeCopy(const aTensor:TPasLLMGraphTensor);
var Row:TPasLLMSizeInt;
    Source:TPasLLMGraphTensor;
begin
 Source:=aTensor.Sources[0];
 for Row:=0 to aTensor.CountRows-1 do begin
  Move(Source.RowPointerAt(Row)^,aTensor.RowPointerAt(Row)^,aTensor.RowSize);
 end;
end;

procedure TPasLLMBackendCPU.ComputeRotateSinks(const aTensor:TPasLLMGraphTensor);
var Row,HeadDim:TPasLLMSizeInt;
begin
 HeadDim:=aTensor.IntegerParameters[PasLLMGraphRotateSinksHeadDim];
 if length(fRoPECache)<HeadDim then begin
  SetLength(fRoPECache,HeadDim);
 end;
 CachedRoPEPrepare(Pointer(@fRoPECache[0]),
                   HeadDim,
                   1,
                   aTensor.FloatParameters[0],
                   aTensor.IntegerParameters[PasLLMGraphRotateSinksRotaryDim]);
 for Row:=0 to aTensor.IntegerParameters[PasLLMGraphRotateSinksCount]-1 do begin
  CachedRoPEMultiHeads(aTensor.RowPointerAt(Row),
                       Pointer(@fRoPECache[0]),
                       aTensor.IntegerParameters[PasLLMGraphRotateSinksCountHeads],
                       HeadDim,
                       aTensor.IntegerParameters[PasLLMGraphRotateSinksRotaryDim],
                       aTensor.IntegerParameters[PasLLMGraphRotateSinksNonInterleaved]<>0);
 end;
end;

procedure TPasLLMBackendCPU.ComputeAttention(const aTensor:TPasLLMGraphTensor);
var Column,CountQueryHeads,MaximumSequenceLength,KVLen,KVStart,EffectiveKVLen,SlidingWindow,ChunkSize,
    LastIndex,HalfWindow,LeftIndex,RightIndex:TPasLLMSizeInt;
    Position:TPasLLMInt64;
    AttentionType:TPasLLMAttentionType;
    SWAType:TPasLLMSWAType;
    Job:TPasLLMBackendCPUJob;
    Keys,Values:TPasLLMGraphTensor;
begin

 CountQueryHeads:=aTensor.IntegerParameters[PasLLMGraphAttentionCountQueryHeads];
 MaximumSequenceLength:=aTensor.IntegerParameters[PasLLMGraphAttentionMaximumSequenceLength];
 AttentionType:=TPasLLMAttentionType(aTensor.IntegerParameters[PasLLMGraphAttentionType]);
 SWAType:=TPasLLMSWAType(aTensor.IntegerParameters[PasLLMGraphAttentionSWAType]);
 Keys:=aTensor.Sources[1];
 Values:=aTensor.Sources[2];

 if length(fAttentionScores)<(CountQueryHeads*MaximumSequenceLength) then begin
  SetLength(fAttentionScores,CountQueryHeads*MaximumSequenceLength);
 end;

 SlidingWindow:=aTensor.IntegerParameters[PasLLMGraphAttentionSlidingWindow];
 if SlidingWindow<1 then begin
  SlidingWindow:=1;
 end;
 ChunkSize:=aTensor.IntegerParameters[PasLLMGraphAttentionChunkSize];
 if ChunkSize<=0 then begin
  ChunkSize:=SlidingWindow;
 end;

 Job.Tensor:=aTensor;
 Job.Scores:=Pointer(@fAttentionScores[0]);
 for Column:=0 to aTensor.Counts[1]-1 do begin

  // Keys and values visible at the position of this column
  Position:=aTensor.IntegerParameters[PasLLMGraphAttentionPosition]+Column;
  if aTensor.IntegerParameters[PasLLMGraphAttentionCausal]=0 then begin
   // Without the causal mask every column sees all columns of the pass
   KVLen:=Min(aTensor.IntegerParameters[PasLLMGraphAttentionPosition]+aTensor.Counts[1],MaximumSequenceLength);
  end else if Position>=MaximumSequenceLength then begin
   KVLen:=MaximumSequenceLength;
  end else begin
   KVLen:=Position+1;
  end;

  // Contiguous slice of a sliding window layer
  KVStart:=0;
  EffectiveKVLen:=KVLen;
  if (AttentionType=TPasLLMAttentionType.SlidingWindow) and (SWAType<>TPasLLMSWAType.None) then begin
   LastIndex:=KVLen-1;
   case SWAType of
    TPasLLMSWAType.Standard:begin
     if KVLen>SlidingWindow then begin
      KVStart:=KVLen-SlidingWindow;
      EffectiveKVLen:=SlidingWindow;
     end;
    end;
    TPasLLMSWAType.Chunked:begin
     KVStart:=(LastIndex div ChunkSize)*ChunkSize;
     EffectiveKVLen:=Min(ChunkSize,KVLen-KVStart);
    end;
    TPasLLMSWAType.Symmetric:begin
     HalfWindow:=SlidingWindow shr 1;
     LeftIndex:=Max(LastIndex-HalfWindow,0);
     RightIndex:=Min(LastIndex+HalfWindow,KVLen-1);
     if RightIndex>=LeftIndex then begin
      KVStart:=LeftIndex;
      EffectiveKVLen:=(RightIndex-LeftIndex)+1;
     end else begin
      KVStart:=LastIndex;
      EffectiveKVLen:=1;
     end;
    end;
    else begin
    end;
   end;
  end;

  Job.Column:=Column;
  Job.Queries:=aTensor.Sources[0].RowPointerAt(Column);
  Job.IsSliding:=AttentionType=TPasLLMAttentionType.SlidingWindow;
  if Job.IsSliding then begin
   Job.KeyBase:=Keys.RowPointerAt(KVStart);
   Job.ValueBase:=Values.RowPointerAt(KVStart);
   Job.KVLen:=EffectiveKVLen;
   Job.ChunkLength:=ChunkSize;
  end else begin
   Job.KeyBase:=Keys.Data;
   Job.ValueBase:=Values.Data;
   Job.KVLen:=KVLen;
   Job.ChunkLength:=0;
  end;

  if CountQueryHeads>1 then begin
   RunParallel(@Job,CountQueryHeads,HeadGranularity(CountQueryHeads,128),AttentionParallelForMethod);
  end else begin
   AttentionParallelForMethod(nil,0,@Job,0,CountQueryHeads-1);
  end;

 end;

end;

procedure TPasLLMBackendCPU.ComputeGatedActivation(const aTensor:TPasLLMGraphTensor);
var Row,Index,Count:TPasLLMSizeInt;
    Output,InputA,InputB:PPasLLMFloatArray;
    AlphaP,AlphaN,Beta,Epsilon:TPasLLMFloat;
begin
 Count:=aTensor.Counts[0];
 AlphaP:=aTensor.FloatParameters[0];
 AlphaN:=aTensor.FloatParameters[1];
 Beta:=aTensor.FloatParameters[2];
 Epsilon:=aTensor.FloatParameters[3];
 for Row:=0 to aTensor.CountRows-1 do begin
  Output:=aTensor.RowPointerAt(Row);
  if assigned(aTensor.Sources[0]) then begin
   InputA:=aTensor.Sources[0].RowPointerAt(Row);
  end else begin
   InputA:=nil;
  end;
  InputB:=aTensor.Sources[1].RowPointerAt(Row);
  case TPasLLMGraphActivation(aTensor.IntegerParameters[0]) of
   TPasLLMGraphActivation.SiLU:begin
    if fUseAssembler then begin
     DoSwiGLU(Output,InputA,InputB,Count);
    end else begin
     PascalDoSwiGLU(Output,InputA,InputB,Count);
    end;
   end;
   TPasLLMGraphActivation.GELU:begin
    if fUseAssembler then begin
     DoaGEGLU(Output,InputA,InputB,Count);
    end else begin
     PascalDoaGEGLU(Output,InputA,InputB,Count);
    end;
   end;
   TPasLLMGraphActivation.XIELU:begin
    for Index:=0 to Count-1 do begin
     Output^[Index]:=XIELU(InputB^[Index],AlphaP,AlphaN,Beta,Epsilon);
    end;
   end;
   TPasLLMGraphActivation.ReLU:begin
    for Index:=0 to Count-1 do begin
     Output^[Index]:=RELU(InputA^[Index])*InputB^[Index];
    end;
   end;
   TPasLLMGraphActivation.ReLU2:begin
    for Index:=0 to Count-1 do begin
     Output^[Index]:=RELU2(InputA^[Index])*InputB^[Index];
    end;
   end;
   TPasLLMGraphActivation.Swish:begin
    for Index:=0 to Count-1 do begin
     Output^[Index]:=SWISH(InputA^[Index])*InputB^[Index];
    end;
   end;
   TPasLLMGraphActivation.SoftPlus:begin
    for Index:=0 to Count-1 do begin
     Output^[Index]:=SoftPlus(InputA^[Index])*InputB^[Index];
    end;
   end;
   TPasLLMGraphActivation.Mish:begin
    for Index:=0 to Count-1 do begin
     Output^[Index]:=MISH(InputA^[Index])*InputB^[Index];
    end;
   end;
   TPasLLMGraphActivation.Linear:begin
    for Index:=0 to Count-1 do begin
     Output^[Index]:=LINEAR(InputA^[Index])*InputB^[Index];
    end;
   end;
   else begin
   end;
  end;
 end;
end;

// Top-k experts by gate logit, weights are the softmax over the selected ones
procedure TPasLLMBackendCPU.ComputeExpertGate(const aTensor:TPasLLMGraphTensor);
type TMask=array[0..7] of TPasLLMUInt32;
var Column,Index,OtherIndex,BestIndex,CountExperts,CountActive:TPasLLMInt32;
    MaxValue,WeightSum,Value:TPasLLMFloat;
    Mask:TMask;
    Logits,Selected:PPasLLMFloatArray;
begin
 CountExperts:=aTensor.Sources[0].Counts[0];
 CountActive:=aTensor.IntegerParameters[0];
 if CountExperts>256 then begin
  raise EPasLLMBackend.Create('At most 256 experts are supported');
 end;

 // Select and weight the active experts for each token.
 for Column:=0 to aTensor.Counts[2]-1 do begin

  Logits:=aTensor.Sources[0].RowPointer(Column,0,0);

  MaxValue:=-Infinity;
  for Index:=0 to CountExperts-1 do begin
   if MaxValue<Logits^[Index] then begin
    MaxValue:=Logits^[Index];
   end;
  end;

  // Selection without repetition, best first
  for Index:=0 to 7 do begin
   Mask[Index]:=0;
  end;
  WeightSum:=0.0;
  for Index:=0 to CountActive-1 do begin
   Selected:=aTensor.RowPointer(Index,Column,0);
   BestIndex:=-1;
   for OtherIndex:=0 to CountExperts-1 do begin
    if ((Mask[OtherIndex shr 5] and (TPasLLMUInt32(1) shl (OtherIndex and 31)))=0) and
       ((BestIndex=-1) or (Logits^[OtherIndex]>Logits^[BestIndex])) then begin
     BestIndex:=OtherIndex;
    end;
   end;
   if BestIndex>=0 then begin
    Value:=Exp(Logits^[BestIndex]-MaxValue);
    WeightSum:=WeightSum+Value;
    Mask[BestIndex shr 5]:=Mask[BestIndex shr 5] or (TPasLLMUInt32(1) shl (BestIndex and 31));
    Selected^[0]:=BestIndex;
    Selected^[1]:=Value;
   end else begin
    Selected^[0]:=0;
    Selected^[1]:=0.0;
   end;
  end;

  // Normalize over the selected experts
  for Index:=0 to CountActive-1 do begin
   Selected:=aTensor.RowPointer(Index,Column,0);
   Selected^[1]:=Selected^[1]/WeightSum;
  end;

 end;
end;

procedure TPasLLMBackendCPU.ComputeSoftcap(const aTensor:TPasLLMGraphTensor);
var Row,Index,Count:TPasLLMSizeInt;
    Output,Input:PPasLLMFloatArray;
    Cap:TPasLLMFloat;
begin
 Count:=aTensor.Counts[0];
 Cap:=aTensor.FloatParameters[0];
 for Row:=0 to aTensor.CountRows-1 do begin
  Output:=aTensor.RowPointerAt(Row);
  Input:=aTensor.Sources[0].RowPointerAt(Row);
  for Index:=0 to Count-1 do begin
   Output^[Index]:=Tanh(Input^[Index]/Cap)*Cap;
  end;
 end;
end;

procedure TPasLLMBackendCPU.ComputeReference(const aTensor:TPasLLMGraphTensor;const aTarget:TPasLLMBackend);
var Row:TPasLLMSizeInt;
    Source:TPasLLMGraphTensor;

 procedure PackDeviceQ80(const aValues:PPasLLMFloatArray;const aPacked:PPasLLMUInt8Array;const aCount:TPasLLMSizeInt);
 const OneOver127:TPasLLMFloat=0.0078740157186985015869140625;
 var Group,Index:TPasLLMSizeInt;
     Input:PPasLLMFloatArray;
     Output:PPasLLMInt8Array;
     Largest,Scale:TPasLLMFloat;
     Quotient:TPasLLMDouble;
 begin
  for Group:=0 to (aCount div 32)-1 do begin

   // Use the full FP32 group scale when rounding the signed eight-bit samples.
   Input:=@aValues^[Group*32];
   Output:=Pointer(@aPacked^[Group*34]);
   Largest:=0.0;
   for Index:=0 to 31 do begin
    Largest:=Max(Largest,abs(Input^[Index]));
   end;
   Scale:=Largest*OneOver127;

   // The shader stores a round-to-nearest-even binary16 scale after the codes.
   if Scale<1e-6 then begin
    FillChar(Output^[0],34,0);
   end else begin
    for Index:=0 to 31 do begin
     Quotient:=TPasLLMDouble(Input^[Index])/TPasLLMDouble(Scale);
     Output^[Index]:=TPasLLMInt8(round(Quotient));
    end;
    PPasLLMUInt16(Pointer(@Output^[32]))^:=Float32ToHalfNearestEven(Scale);
   end;
  end;
 end;

begin
 // Device kernels implement the scalar packing format. Host SIMD packers use their native rounding sequence.
 if (aTarget is TPasLLMBackendCPU) or (aTensor.Operation<>TPasLLMGraphOperation.Quantize) or
    (not (aTensor.DataType in [TPasLLMTensorDataType.Q80,TPasLLMTensorDataType.F8_E5M2])) then begin
  inherited ComputeReference(aTensor,aTarget);
  exit;
 end;

 // Build each packed reference row from the same full-precision inputs the shader reads.
 Source:=aTensor.Sources[0];
 for Row:=0 to aTensor.CountRows-1 do begin
  if aTensor.DataType=TPasLLMTensorDataType.Q80 then begin
   PackDeviceQ80(Source.RowPointerAt(Row),aTensor.RowPointerAt(Row),aTensor.Counts[0]);
  end else begin
   PascalQuantizeF8E5M2(Source.RowPointerAt(Row),aTensor.RowPointerAt(Row),aTensor.Counts[0]);
  end;
 end;
end;

procedure TPasLLMBackendCPU.Compute(const aTensor:TPasLLMGraphTensor);
begin
 case aTensor.Operation of
  TPasLLMGraphOperation.Fill:begin
   ComputeFill(aTensor);
  end;
  TPasLLMGraphOperation.GetRows:begin
   ComputeGetRows(aTensor);
  end;
  TPasLLMGraphOperation.Quantize:begin
   ComputeQuantize(aTensor);
  end;
  TPasLLMGraphOperation.MatMul,
  TPasLLMGraphOperation.MatMulExpert:begin
   ComputeMatMul(aTensor);
  end;
  TPasLLMGraphOperation.Add,
  TPasLLMGraphOperation.AddExpertScaled:begin
   ComputeAdd(aTensor);
  end;
  TPasLLMGraphOperation.Scale:begin
   ComputeScale(aTensor);
  end;
  TPasLLMGraphOperation.Clip:begin
   ComputeClip(aTensor);
  end;
  TPasLLMGraphOperation.RMSNorm:begin
   ComputeRMSNorm(aTensor);
  end;
  TPasLLMGraphOperation.RoPE:begin
   ComputeRoPE(aTensor);
  end;
  TPasLLMGraphOperation.Copy:begin
   ComputeCopy(aTensor);
  end;
  TPasLLMGraphOperation.RotateSinks:begin
   ComputeRotateSinks(aTensor);
  end;
  TPasLLMGraphOperation.Attention:begin
   ComputeAttention(aTensor);
  end;
  TPasLLMGraphOperation.GatedActivation:begin
   ComputeGatedActivation(aTensor);
  end;
  TPasLLMGraphOperation.ExpertGate:begin
   ComputeExpertGate(aTensor);
  end;
  TPasLLMGraphOperation.Softcap:begin
   ComputeSoftcap(aTensor);
  end;
  else begin
   raise EPasLLMBackend.Create('Operation not supported by the CPU backend');
  end;
 end;
end;

initialization

 // Initialize TensorDataTypeDotProductMatrix* arrays
 InitializeTensorDataTypeMatrices;

end.
