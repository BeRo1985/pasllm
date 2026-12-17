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
unit PasLLM.Arch.QwenHybrid;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.Language,PasLLM.Arch.MTP;

type TPasLLMQwenDeltaRowEvent=procedure(const aRow,aLayer:TPasLLMInt32) of object;

     TPasLLMQwenDeltaState=record
      History:TPasLLMFloatDynamicArray;
      Memory:TPasLLMFloatDynamicArray;
      Conv:TPasLLMFloatDynamicArray;
      Decay:TPasLLMFloatDynamicArray;
      TimeBias:TPasLLMFloatDynamicArray;
      Norm:TPasLLMFloatDynamicArray;
      DeviceParameters:TPasLLMFloatDynamicArray;
     end;

     TPasLLMQwenLayerState=record
      Prefix:string;
      IsDelta:boolean;
      InputNorm:TPasLLMFloatDynamicArray;
      PostNorm:TPasLLMFloatDynamicArray;
      QueryNorm:TPasLLMFloatDynamicArray;
      KeyNorm:TPasLLMFloatDynamicArray;
      BlockNorms:TPasLLMFloatDynamicArray;
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
      Delta:TPasLLMQwenDeltaState;
     end;
     PPasLLMQwenLayerState=^TPasLLMQwenLayerState;
     TPasLLMQwenLayerStates=array of TPasLLMQwenLayerState;

     // Buffers shared by all layers between the reservation pass and token submission.
     PPasLLMQwenDecodeBatch=^TPasLLMQwenDecodeBatch;
     TPasLLMQwenDecodeBatch=record
      GPU:TPasLLMBackendGPU;
      Input:TPasLLMGPUBuffer;
      State:TPasLLMGPUBuffer;
      Partials:TPasLLMGPUBuffer;
      Upload:TPasLLMFloatDynamicArray;
      Rotary:TPasLLMFloatDynamicArray;
      Tiles:TPasLLMInt32;
      Recording:boolean;
     end;

     TPasLLMQwenLayerVisit=procedure(const aLayer,aPosition:TPasLLMInt32;
                                     var aHidden:TPasLLMFloatDynamicArray) of object;

     { TPasLLMQwenHybridDecoder }
     TPasLLMQwenHybridDecoder=class(TPasLLMLanguageDecoder)
      private
       fLayers:TPasLLMQwenLayerStates;
       fVisit:TPasLLMQwenLayerVisit;
       fFinalNorm:TPasLLMFloatDynamicArray;
       fWidth:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fKVHeads:TPasLLMInt32;
       fHeadWidth:TPasLLMInt32;
       fKeyHeads:TPasLLMInt32;
       fValueHeads:TPasLLMInt32;
       fKeyWidth:TPasLLMInt32;
       fValueWidth:TPasLLMInt32;
       fKernel:TPasLLMInt32;
       fExperts:TPasLLMInt32;
       fTop:TPasLLMInt32;
       fRotary:TPasLLMInt32;
       fSections:TPasLLMLanguagePosition;
       fFrequency:TPasLLMFloatDynamicArray;
       fEpsilon:TPasLLMFloat;
       fLength:TPasLLMInt32;
       procedure LoadNorms(var aLayer:TPasLLMQwenLayerState);
       function RotaryTable(const aRoPE:TPasLLMLanguagePosition):TPasLLMFloatDynamicArray;
       procedure RotateHeads(var aValues:TPasLLMFloatDynamicArray;const aHeads:TPasLLMInt32;const aTable:TPasLLMFloatDynamicArray);
       procedure ReserveKV(var aLayer:TPasLLMQwenLayerState;const aRows:TPasLLMInt32);
       function AttentionRow(var aLayer:TPasLLMQwenLayerState;const aJoined,aKey,aValue,aTable:TPasLLMFloatDynamicArray;
                             const aPosition:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Attention(var aLayer:TPasLLMQwenLayerState;const aInput:TPasLLMFloatDynamicArray;
                          const aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition):TPasLLMFloatDynamicArray;
       function PromptAttention(var aLayer:TPasLLMQwenLayerState;const aInput:TPasLLMFloatDynamicArray;
                                const aPositions,aRoPE:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function PromptFeedForward(const aIndex:TPasLLMInt32;const aInput:TPasLLMFloatDynamicArray;
                                  const aPositions:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function DevicePromptLayer(var aLayer:TPasLLMQwenLayerState;var aHidden:TPasLLMFloatDynamicArray;
                                  const aLayerIndex,aPositions,aRoPE:TPasLLMInt32;out aComplete:boolean;
                                  const aBatch:PPasLLMQwenDecodeBatch=nil):boolean;
       procedure CaptureDeltaRow(const aRow,aLayer:TPasLLMInt32);
       function States(const aFirst,aLast:TPasLLMInt32):TPasLLMLanguageStates;
      protected
       function LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates; override;
       procedure VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                            out aRows:TPasLLMFloatDynamicArrayDynamicArray); override;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       procedure RepeatLayers(const aStart,aCount,aPasses:TPasLLMInt32;const aVisit:TPasLLMQwenLayerVisit);
       procedure Reset; override;
       function CachedPositions:TPasLLMInt32; override;
       function MutableStates:TPasLLMLanguageStates; override;
       procedure Truncate(const aPosition:TPasLLMInt32); override;
       function TryDeviceToken(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                               out aHidden,aLogits:TPasLLMFloatDynamicArray):boolean;
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray); override;
       // Evaluate up to 32 text tokens from aPosition on, the first at the rotary position aRoPE, and leave the same
       // state as single steps would.
       procedure StepBlock(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                           out aRows:TPasLLMFloatDynamicArrayDynamicArray);
       function EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens; override;
     end;

     { TPasLLMQwenHybridMTPHead }
     TPasLLMQwenHybridMTPHead=class(TPasLLMMTPHead)
      private
       fDecoder:TPasLLMQwenHybridDecoder;
       fLayer:TPasLLMQwenLayerState;
       fEmbeddingNorm:TPasLLMFloatDynamicArray;
       fHiddenNorm:TPasLLMFloatDynamicArray;
       fOutputNorm:TPasLLMFloatDynamicArray;
       fEmbeddingName:string;
       fOutputName:string;
       fExpertPrefix:string;
      protected
       procedure DoStep(const aToken,aPosition:TPasLLMInt32;const aPrevious:TPasLLMFloatDynamicArray;
                        const aNeedLogits:boolean;out aHidden,aLogits:TPasLLMFloatDynamicArray); override;
       procedure DoTruncate(const aCount:TPasLLMInt32); override;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       class function Available(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject):boolean; override;
       function TryPrime(const aTokens,aRope:TPasLLMInt32DynamicArray;
                         const aPrevious:TPasLLMFloatDynamicArrayDynamicArray):boolean; override;
     end;

function PasLLMQwenDelta(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                         const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;
                         const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;
                         const aSigmoidGate:boolean=false):TPasLLMFloatDynamicArray;

function PasLLMQwenDeltaRows(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                             const aWidth,aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;
                             const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;
                             const aSigmoidGate:boolean;const aLayer:TPasLLMInt32;
                             const aAfterRow:TPasLLMQwenDeltaRowEvent;
                             const aQueries:PPasLLMFloatDynamicArray=nil;
                             const aWholeWindow:boolean=false):TPasLLMFloatDynamicArray;

function PasLLMQwenTryDeltaHead(const aQuery,aKey,aValue,aMemory,aCore:PPasLLMFloatArray;
                                const aKeyWidth,aValueWidth:TPasLLMInt32;const aDecay,aRate:TPasLLMFloat):boolean;

function PasLLMQwenTopIndices(const aScores:TPasLLMFloatDynamicArray;const aK:TPasLLMInt32):TPasLLMInt32DynamicArray;
function PasLLMQwenNorm(const aInput,aWeight:TPasLLMFloatDynamicArray;const aEpsilon:TPasLLMFloat;
                        const aOffsetWeight:boolean):TPasLLMFloatDynamicArray;
procedure PasLLMQwenResetDelta(const aWeights:TPasLLMLanguageWeights;var aState:TPasLLMQwenDeltaState);
function PasLLMQwenDenseMLP(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;
                            const aInput:TPasLLMFloatDynamicArray;const aPositions:TPasLLMInt32=1):TPasLLMFloatDynamicArray;
function PasLLMQwenExperts(const aWeights:TPasLLMLanguageWeights;const aHF,aGG:string;const aInput:TPasLLMFloatDynamicArray;
                           const aExperts,aTop:TPasLLMInt32;const aNormTop:boolean;const aBatchRouted:boolean=false):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Math,PasMP,PasLLM.Tensor,PasLLM.Arch.HeartMuLa.Transformer,PasLLM.Arch.QwenHybrid.Vision;

type { TPasLLMQwenDeltaHeads }

     // Each worker advances the same value heads across all positions in order.
     TPasLLMQwenDeltaHeads=class
      private
       fPrepared:PPasLLMFloatArray;
       fMemory:PPasLLMFloatArray;
       fCore:PPasLLMFloatArray;
       fKeyHeads:TPasLLMInt32;
       fValueHeads:TPasLLMInt32;
       fKeyWidth:TPasLLMInt32;
       fValueWidth:TPasLLMInt32;
       fPositions:TPasLLMInt32;
       procedure AdvanceRow(const aPrepared,aCore:PPasLLMFloatArray;const aFromIndex,aToIndex:TPasMPNativeInt);
      public
       constructor Create;
       destructor Destroy; override;
       procedure Advance(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                         const aFromIndex,aToIndex:TPasMPNativeInt);
     end;

{ TPasLLMQwenDeltaHeads }

constructor TPasLLMQwenDeltaHeads.Create;
begin
 inherited Create;
end;

destructor TPasLLMQwenDeltaHeads.Destroy;
begin
 inherited Destroy;
end;

{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
type PPasLLMDeltaBlock=^TPasLLMDeltaBlock;
     TPasLLMDeltaBlock=record
      Query:PPasLLMFloatArray;
      Key:PPasLLMFloatArray;
      Value:PPasLLMFloatArray;
      Memory:PPasLLMFloatArray;
      Core:PPasLLMFloatArray;
      KeyWidth:TPasLLMInt32;
      ValueWidth:TPasLLMInt32;
      Decay:TPasLLMFloat;
      Rate:TPasLLMFloat;
     end;

// Each lane follows one column in key order. Separate products and sums match the Single recurrence.
procedure DeltaHeadAVX2(const aBlock:PPasLLMDeltaBlock); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 mov r8,[rcx+8]
 mov r9,[rcx]
 mov r11d,[rcx+44]
 shl r11,2
 xor r10d,r10d
 @Columns:
 mov rdx,[rcx+24]
 add rdx,r10
 vxorps ymm0,ymm0,ymm0
 vbroadcastss ymm1,dword ptr [rcx+48]
 xor eax,eax
 @Predict:
 vmulps ymm2,ymm1,[rdx]
 vmovups [rdx],ymm2
 vbroadcastss ymm3,dword ptr [r8+rax*4]
 vmulps ymm2,ymm2,ymm3
 vaddps ymm0,ymm0,ymm2
 add rdx,r11
 inc eax
 cmp eax,[rcx+40]
 jb @Predict

 mov rdx,[rcx+16]
 vmovups ymm2,[rdx+r10]
 vsubps ymm0,ymm2,ymm0
 vbroadcastss ymm1,dword ptr [rcx+52]
 vmulps ymm0,ymm0,ymm1
 mov rdx,[rcx+24]
 add rdx,r10
 vxorps ymm1,ymm1,ymm1
 xor eax,eax
 @Update:
 vbroadcastss ymm2,dword ptr [r8+rax*4]
 vmulps ymm2,ymm2,ymm0
 vaddps ymm2,ymm2,[rdx]
 vmovups [rdx],ymm2
 vbroadcastss ymm3,dword ptr [r9+rax*4]
 vmulps ymm2,ymm2,ymm3
 vaddps ymm1,ymm1,ymm2
 add rdx,r11
 inc eax
 cmp eax,[rcx+40]
 jb @Update
 mov rdx,[rcx+32]
 vmovups [rdx+r10],ymm1
 add r10,32
 cmp r10,r11
 jb @Columns
 vzeroupper
end;
{$ifend}

function PasLLMQwenTryDeltaHead(const aQuery,aKey,aValue,aMemory,aCore:PPasLLMFloatArray;
                                const aKeyWidth,aValueWidth:TPasLLMInt32;const aDecay,aRate:TPasLLMFloat):boolean;
{$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
var Block:TPasLLMDeltaBlock;
{$ifend}
begin

 result:=false;
 {$if defined(cpuamd64) and (defined(fpc) or defined(Windows))}
 if ((PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0) and
    (aKeyWidth>0) and (aValueWidth>0) and ((aValueWidth and 7)=0) then begin
  Block.Query:=aQuery;
  Block.Key:=aKey;
  Block.Value:=aValue;
  Block.Memory:=aMemory;
  Block.Core:=aCore;
  Block.KeyWidth:=aKeyWidth;
  Block.ValueWidth:=aValueWidth;
  Block.Decay:=aDecay;
  Block.Rate:=aRate;
  DeltaHeadAVX2(@Block);
  result:=true;
 end;
 {$ifend}

end;

// Each head reads its shared query and key and owns its rows of the memory and of the core.
// Reuse the head partition across the block without a barrier between positions.
procedure TPasLLMQwenDeltaHeads.Advance(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                                        const aFromIndex,aToIndex:TPasMPNativeInt);
var Position,Stride,Values:TPasLLMInt32;
begin
 Values:=fValueHeads*fValueWidth;
 Stride:=(2*fKeyHeads*fKeyWidth)+Values+(2*fValueHeads);
 for Position:=0 to fPositions-1 do begin
  AdvanceRow(@fPrepared^[Position*Stride],@fCore^[Position*Values],aFromIndex,aToIndex);
 end;
end;

// Each head owns a disjoint slice of the recurrent matrix.
procedure TPasLLMQwenDeltaHeads.AdvanceRow(const aPrepared,aCore:PPasLLMFloatArray;
                                          const aFromIndex,aToIndex:TPasMPNativeInt);
var Head,Index,Channel,KeyBase,ValueBase,KeyCount,GateBase,Cell:TPasLLMInt32;
    Decay,Rate,Query,Key:TPasLLMFloat;
    Entry:PPasLLMFloat;
    Difference:TPasLLMFloatDynamicArray;
begin

 KeyCount:=fKeyHeads*fKeyWidth;
 GateBase:=(2*KeyCount)+(fValueHeads*fValueWidth);
 Difference:=nil;
 for Head:=aFromIndex to aToIndex do begin

  KeyBase:=(Head div (fValueHeads div fKeyHeads))*fKeyWidth;
  ValueBase:=Head*fValueWidth;
  Decay:=aPrepared^[GateBase+Head];
  Rate:=aPrepared^[(GateBase+fValueHeads)+Head];
  if PasLLMQwenTryDeltaHead(@aPrepared^[KeyBase],@aPrepared^[KeyCount+KeyBase],@aPrepared^[(2*KeyCount)+ValueBase],
                            @fMemory^[TPasLLMSizeInt(Head)*fKeyWidth*fValueWidth],@aCore^[ValueBase],
                            fKeyWidth,fValueWidth,Decay,Rate) then begin
   continue;
  end;

  // Predict the value from decayed memory, then write the beta-scaled residual back.
  if not assigned(Difference) then begin
   SetLength(Difference,fValueWidth);
  end;
  FillChar(Difference[0],fValueWidth*SizeOf(TPasLLMFloat),0);
  for Index:=0 to fKeyWidth-1 do begin
   Key:=aPrepared^[(KeyCount+KeyBase)+Index];
   Cell:=((Head*fKeyWidth)+Index)*fValueWidth;
   for Channel:=0 to fValueWidth-1 do begin
    Entry:=@fMemory^[Cell+Channel];
    Entry^:=Entry^*Decay;
    Difference[Channel]:=Difference[Channel]+(Entry^*Key);
   end;
  end;

  for Channel:=0 to fValueWidth-1 do begin
   Difference[Channel]:=(aPrepared^[((2*KeyCount)+ValueBase)+Channel]-Difference[Channel])*Rate;
  end;

  // Read with the current query after the update.
  for Index:=0 to fKeyWidth-1 do begin
   Query:=aPrepared^[KeyBase+Index];
   Key:=aPrepared^[(KeyCount+KeyBase)+Index];
   Cell:=((Head*fKeyWidth)+Index)*fValueWidth;
   for Channel:=0 to fValueWidth-1 do begin
    Entry:=@fMemory^[Cell+Channel];
    Entry^:=Entry^+(Key*Difference[Channel]);
    aCore^[ValueBase+Channel]:=aCore^[ValueBase+Channel]+(Entry^*Query);
   end;
  end;

 end;

end;

function Sigmoid(const aValue:TPasLLMFloat):TPasLLMFloat;
var Negative:TPasLLMFloat;
begin
 if aValue<0.0 then begin
  Negative:=exp(aValue);
  result:=Negative/(1.0+Negative);
 end else begin
  result:=1.0/(1.0+exp(-aValue));
 end;
end;

function SoftPlus(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 if aValue>20.0 then begin
  result:=aValue;
 end else begin
  result:=lnxp1(exp(aValue));
 end;
end;

procedure RequireSize(const aValues:TPasLLMFloatDynamicArray;const aCount:TPasLLMInt64;const aName:string);
begin
 if length(aValues)<>aCount then begin
  raise ERangeError.CreateFmt('Qwen %s has %d elements, expected %d',[aName,length(aValues),aCount]);
 end;
end;

function Norm(const aInput,aWeight:TPasLLMFloatDynamicArray;const aEpsilon:TPasLLMFloat;
              const aOffsetWeight:boolean):TPasLLMFloatDynamicArray;
var Base,Index,Width:TPasLLMInt32;
    Sum,Offset:TPasLLMDouble;
    Scale:TPasLLMFloat;
begin

 result:=nil;
 Width:=length(aWeight);
 if (Width=0) or ((length(aInput) mod Width)<>0) then begin
  raise ERangeError.Create('Invalid Qwen RMSNorm dimensions');
 end;

 Offset:=ord(aOffsetWeight);
 SetLength(result,length(aInput));
 Base:=0;
 while Base<length(result) do begin

  Sum:=0.0;
  for Index:=0 to Width-1 do begin
   Sum:=Sum+sqr(TPasLLMDouble(aInput[Base+Index]));
  end;
  Scale:=1.0/sqrt((Sum/Width)+aEpsilon);

  for Index:=0 to Width-1 do begin
   result[Base+Index]:=(aInput[Base+Index]*Scale)*(Offset+aWeight[Index]);
  end;
  inc(Base,Width);

 end;

end;

// The shared normalization helper accepts either direct or offset scale weights.
function PasLLMQwenNorm(const aInput,aWeight:TPasLLMFloatDynamicArray;const aEpsilon:TPasLLMFloat;
                        const aOffsetWeight:boolean):TPasLLMFloatDynamicArray;
begin
 result:=Norm(aInput,aWeight,aEpsilon,aOffsetWeight);
end;

procedure Add(var aTarget:TPasLLMFloatDynamicArray;const aBranch:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Value:PPasLLMFloat;
begin

 RequireSize(aBranch,length(aTarget),'residual');
 for Index:=0 to length(aTarget)-1 do begin
  Value:=@aTarget[Index];
  Value^:=Value^+aBranch[Index];
 end;

end;

// Apply depthwise causal convolution to the packed Q, K, V channels.
procedure Convolve(var aValues,aHistory:TPasLLMFloatDynamicArray;const aWeight:TPasLLMFloatDynamicArray;
                   const aKernel:TPasLLMInt32);
var Channel,Tap,Base:TPasLLMInt32;
    Sum:TPasLLMFloat;
begin

 RequireSize(aWeight,TPasLLMInt64(length(aValues))*aKernel,'convolution kernel');
 if length(aHistory)=0 then begin
  SetLength(aHistory,length(aWeight));
 end;
 RequireSize(aHistory,length(aWeight),'convolution state');

 for Channel:=0 to length(aValues)-1 do begin

  Base:=Channel*aKernel;
  if aKernel>1 then begin
   Move(aHistory[Base+1],aHistory[Base],(aKernel-1)*SizeOf(TPasLLMFloat));
  end;
  aHistory[(Base+aKernel)-1]:=aValues[Channel];

  Sum:=0.0;
  for Tap:=0 to aKernel-1 do begin
   Sum:=Sum+(aHistory[Base+Tap]*aWeight[Base+Tap]);
  end;
  aValues[Channel]:=Sum*Sigmoid(Sum);

 end;

end;

// The convolution kernel, the gated norm, the decay rates and the time bias of a layer in one immutable device array,
// and the convolution history the device advances.
procedure PrepareDeviceParameters(var aState:TPasLLMQwenDeltaState;const aValueWidth,aValueHeads:TPasLLMInt32);
var NormOffset,DecayOffset,Index:TPasLLMInt32;
begin

 NormOffset:=length(aState.Conv);
 DecayOffset:=NormOffset+aValueWidth;
 if length(aState.DeviceParameters)=0 then begin
  SetLength(aState.DeviceParameters,DecayOffset+(2*aValueHeads));
  Move(aState.Conv[0],aState.DeviceParameters[0],NormOffset*SizeOf(TPasLLMFloat));
  Move(aState.Norm[0],aState.DeviceParameters[NormOffset],aValueWidth*SizeOf(TPasLLMFloat));
  for Index:=0 to aValueHeads-1 do begin
   aState.DeviceParameters[DecayOffset+Index]:=exp(aState.Decay[Index]);
  end;
  Move(aState.TimeBias[0],aState.DeviceParameters[DecayOffset+aValueHeads],aValueHeads*SizeOf(TPasLLMFloat));
 end;
 if length(aState.History)=0 then begin
  SetLength(aState.History,NormOffset);
 end;

end;

// Once the five matrices are resident, the complete DeltaNet layer needs one submission.
function DeviceDelta(const aWeights:TPasLLMLanguageWeights;const aDevice:TPasLLMBackendGPU;const aPrefix:string;
                     const aInput:TPasLLMFloatDynamicArray;const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;
                     const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;const aSigmoidGate:boolean;
                     out aOutput:TPasLLMFloatDynamicArray):boolean;
var QKV,Z,Alpha,Beta,OutProj:TPasLLMPackedMatrix;
    Context:TPasLLMGPUContext;
    Raw,Prepared,Core,Gated,History,Memory,Params:TPasLLMGPUBuffer;
    Project,Convolution,Update,Gate:TPasLLMGPUKernel;
    Values,Channels,NormOffset:TPasLLMInt32;

 function Match(const aMatrix:TPasLLMPackedMatrix;const aWidth,aRows:TPasLLMInt32):boolean;
 begin
  result:=assigned(aMatrix) and (aMatrix.Width=aWidth) and (aMatrix.Rows=aRows) and
          (aMatrix.PermutedHeads=(aValueHeads<>aKeyHeads));
 end;

begin

 result:=false;
 if (aKeyWidth>128) or (aValueWidth>128) then begin
  exit;
 end;
 Values:=aValueHeads*aValueWidth;
 Channels:=((2*aKeyHeads)*aKeyWidth)+Values;
 QKV:=aWeights.CachedMatrix(aPrefix+'in_proj_qkv.weight');
 if not Match(QKV,length(aInput),Channels) then begin
  exit;
 end;
 Z:=aWeights.CachedMatrix(aPrefix+'in_proj_z.weight');
 Alpha:=aWeights.CachedMatrix(aPrefix+'in_proj_a.weight');
 Beta:=aWeights.CachedMatrix(aPrefix+'in_proj_b.weight');
 OutProj:=aWeights.CachedMatrix(aPrefix+'out_proj.weight');
 if (not Match(Z,length(aInput),Values)) or (not Match(Alpha,length(aInput),aValueHeads)) or
    (not Match(Beta,length(aInput),aValueHeads)) or (not Match(OutProj,Values,length(aInput))) then begin
  exit;
 end;

 NormOffset:=length(aState.Conv);
 PrepareDeviceParameters(aState,aValueWidth,aValueHeads);

 Context:=aDevice.GPUContext;
 Context.Lock.Acquire;
 try
  // Acquire history last. It becomes device-owned only when this layer can advance there.
  Params:=aWeights.StateBuffer(Context,aState.DeviceParameters,false);
  if not assigned(Params) then begin
   exit;
  end;
  Memory:=aWeights.StateBuffer(Context,aState.Memory);
  if not assigned(Memory) then begin
   exit;
  end;
  History:=aWeights.StateBuffer(Context,aState.History);
  if not assigned(History) then begin
   exit;
  end;

  SetLength(aOutput,OutProj.Rows);
  aWeights.PrepareVectors(Context,aInput,aOutput);
  Raw:=aWeights.Scratch(Context,0,(Channels+Values)+(2*aValueHeads));
  Prepared:=aWeights.Scratch(Context,1,Channels+(2*aValueHeads));
  Core:=aWeights.Scratch(Context,2,Values);
  Gated:=aWeights.Scratch(Context,3,Values);
  Project:=Context.GetKernel('ggufvector',[],[]);
  Convolution:=Context.GetKernel('qwenconv',[],[]);
  Update:=Context.GetKernel('qwendelta',[],[]);
  Gate:=Context.GetKernel('qwendeltagate',[],[]);

  aDevice.BeginKernelBatch;
  try
   QKV.RecordProjection(aDevice,Project,aWeights.VectorInput,Raw);
   Z.RecordProjection(aDevice,Project,aWeights.VectorInput,Raw,Channels);
   Alpha.RecordProjection(aDevice,Project,aWeights.VectorInput,Raw,Channels+Values);
   Beta.RecordProjection(aDevice,Project,aWeights.VectorInput,Raw,(Channels+Values)+aValueHeads);

   aDevice.RecordKernel(Convolution,[Raw,Params,History,Prepared],['keyWidth','valueWidth','keyHeads','valueHeads','taps'],
                        [aKeyWidth,aValueWidth,aKeyHeads,aValueHeads,aKernel],(2*aKeyHeads)+aValueHeads);
   aDevice.RecordKernel(Update,[Prepared,Memory,Core],['keyWidth','valueWidth','keyHeads','valueHeads'],
                        [aKeyWidth,aValueWidth,aKeyHeads,aValueHeads],(aValueWidth+15) div 16,aValueHeads);
   aDevice.RecordKernel(Gate,[Core,Raw,Params,Gated],['width','keyHeads','valueHeads','zOffset','normOffset','epsilon','sigmoidGate'],
                        [aValueWidth,aKeyHeads,aValueHeads,Channels,NormOffset,PPasLLMUInt32(@aEpsilon)^,ord(aSigmoidGate)],aValueHeads);
   OutProj.RecordProjection(aDevice,Project,Gated,aWeights.VectorOutput);
  except
   aDevice.EndKernelBatch(false);
   raise;
  end;
  aDevice.EndKernelBatch(true);

  Context.ReadBuffer(aWeights.VectorOutput,0,pointer(aOutput),length(aOutput)*SizeOf(TPasLLMFloat));
  aWeights.CountResident(length(QKV.Tiles)+length(Z.Tiles)+length(Alpha.Tiles)+length(Beta.Tiles)+length(OutProj.Tiles));
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

// Read the constant parameters of a Gated DeltaNet layer and allocate its recurrent memory on first use.
procedure PrepareDelta(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;
                       const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;var aState:TPasLLMQwenDeltaState);
var KeyCount,ValueCount:TPasLLMInt32;
begin

 if ((aKeyHeads<=0) or (aValueHeads<=0)) or (((aKeyWidth<=0) or (aValueWidth<=0)) or
    ((aKernel<1) or ((aValueHeads mod aKeyHeads)<>0))) then begin
  raise ERangeError.Create('Invalid Qwen Gated DeltaNet dimensions');
 end;

 KeyCount:=aKeyHeads*aKeyWidth;
 ValueCount:=aValueHeads*aValueWidth;
 if length(aState.Conv)=0 then begin
  aState.Conv:=aWeights.Read(aPrefix+'conv1d.weight');
  aState.Decay:=aWeights.Read(aPrefix+'A_log');
  aState.TimeBias:=aWeights.Read(aPrefix+'dt_bias');
  aState.Norm:=aWeights.Read(aPrefix+'norm.weight');
 end;

 RequireSize(aState.Decay,aValueHeads,'delta log-decays');
 RequireSize(aState.TimeBias,aValueHeads,'delta time bias');
 RequireSize(aState.Norm,aValueWidth,'delta gated norm');
 if length(aState.Memory)=0 then begin
  SetLength(aState.Memory,TPasLLMSizeInt(ValueCount)*aKeyWidth);
 end;
 RequireSize(aState.Memory,TPasLLMInt64(ValueCount)*aKeyWidth,'delta state');
 RequireSize(aState.Conv,((2*TPasLLMInt64(KeyCount))+ValueCount)*aKernel,'convolution kernel');

end;

// Capture the raw queries for the refiner before normalization, then append the two gates.
procedure PrepareDeltaRow(const aQKV,aAlpha,aBeta:PPasLLMFloatArray;const aQuery:PPasLLMFloat;
                          const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth:TPasLLMInt32;
                          const aState:TPasLLMQwenDeltaState);
var Head,Index,KeyBase,KeyCount,GateBase:TPasLLMInt32;
    QueryNorm,KeyNorm:TPasLLMFloat;
    SquareQ,SquareK:TPasLLMDouble;
begin

 KeyCount:=aKeyHeads*aKeyWidth;
 if assigned(aQuery) then begin
  Move(aQKV^[0],aQuery^,KeyCount*SizeOf(TPasLLMFloat));
 end;

 // Normalize each shared query and key once before expanding them over the value heads.
 for Head:=0 to aKeyHeads-1 do begin

  KeyBase:=Head*aKeyWidth;
  SquareQ:=1.0e-6;
  SquareK:=1.0e-6;
  for Index:=0 to aKeyWidth-1 do begin
   SquareQ:=SquareQ+sqr(TPasLLMDouble(aQKV^[KeyBase+Index]));
   SquareK:=SquareK+sqr(TPasLLMDouble(aQKV^[(KeyCount+KeyBase)+Index]));
  end;
  QueryNorm:=1.0/sqrt(SquareQ*aKeyWidth);
  KeyNorm:=1.0/sqrt(SquareK);
  for Index:=0 to aKeyWidth-1 do begin
   aQKV^[KeyBase+Index]:=aQKV^[KeyBase+Index]*QueryNorm;
   aQKV^[(KeyCount+KeyBase)+Index]:=aQKV^[(KeyCount+KeyBase)+Index]*KeyNorm;
  end;

 end;

 GateBase:=(2*KeyCount)+(aValueHeads*aValueWidth);
 for Head:=0 to aValueHeads-1 do begin
  aQKV^[GateBase+Head]:=exp(-exp(aState.Decay[Head])*SoftPlus(aAlpha^[Head]+aState.TimeBias[Head]));
  aQKV^[(GateBase+aValueHeads)+Head]:=Sigmoid(aBeta^[Head]);
 end;
end;

// The same recurrence handles a single decode step and a block of prepared window positions.
function AdvanceDeltaRows(const aWeights:TPasLLMLanguageWeights;const aDevice:TPasLLMBackendGPU;
                          const aPrepared:TPasLLMFloatDynamicArray;const aZ:PPasLLMFloatArray;
                          const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aPositions:TPasLLMInt32;
                          const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;
                          const aSigmoidGate:boolean):TPasLLMFloatDynamicArray;
var Core:TPasLLMFloatDynamicArray;
    Index,ValueCount,Stride:TPasLLMInt32;
    Heads:TPasLLMQwenDeltaHeads;
    Pool:TPasMP;
    OnDevice:boolean;
begin

 ValueCount:=aPositions*aValueHeads*aValueWidth;
 SetLength(Core,ValueCount);
 OnDevice:=false;
 if assigned(aDevice) then begin
  Stride:=length(aPrepared) div aPositions;
  OnDevice:=aWeights.RunRecurrent(aDevice,'qwendelta',aPrepared,aState.Memory,Core,
                                  ['keyWidth','valueWidth','keyHeads','valueHeads',
                                   'positions','inputStride','outputStride'],
                                  [aKeyWidth,aValueWidth,aKeyHeads,aValueHeads,
                                   aPositions,Stride,aValueHeads*aValueWidth],(aValueWidth+15) div 16,aValueHeads);
 end;

 // The value heads advance independently, on the workers when there are any.
 if not OnDevice then begin
  Heads:=TPasLLMQwenDeltaHeads.Create;
  try
   Heads.fPrepared:=pointer(aPrepared);
   Heads.fPositions:=aPositions;
   Heads.fMemory:=pointer(aState.Memory);
   Heads.fCore:=pointer(Core);
   Heads.fKeyHeads:=aKeyHeads;
   Heads.fValueHeads:=aValueHeads;
   Heads.fKeyWidth:=aKeyWidth;
   Heads.fValueWidth:=aValueWidth;
   Pool:=aWeights.HostPool;
   if assigned(Pool) and (aValueHeads>1) then begin
    {$if declared(PasMPStaticRanges)}
    Pool.ParallelForStatic(nil,0,aValueHeads-1,Heads.Advance);
    {$else}
    Pool.Invoke(Pool.ParallelFor(nil,0,aValueHeads-1,Heads.Advance,1,PasMPDefaultDepth,nil,0,0,0,false));
    {$ifend}
   end else begin
    Heads.Advance(nil,0,nil,0,aValueHeads-1);
   end;
  finally
   FreeAndNil(Heads);
  end;
 end;

 Core:=Norm(Core,aState.Norm,aEpsilon,false);
 if aSigmoidGate then begin
  result:=nil;
  SetLength(result,ValueCount);
  Move(aZ^[0],result[0],ValueCount*SizeOf(TPasLLMFloat));
  aWeights.Activate(pointer(result),ValueCount,TPasLLMActivation.Sigmoid);
  for Index:=0 to ValueCount-1 do begin
   result[Index]:=Core[Index]*result[Index];
  end;
 end else begin
  result:=Core;
  aWeights.Activate(pointer(result),ValueCount,TPasLLMActivation.SwiGLU,0.0,aZ,pointer(Core));
 end;

end;

// Streaming and verification advance the convolution history one row at a time.
function DeltaCore(const aWeights:TPasLLMLanguageWeights;const aDevice:TPasLLMBackendGPU;
                   const aQKV,aZ,aAlpha,aBeta:TPasLLMFloatDynamicArray;
                   const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;
                   const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;const aSigmoidGate:boolean;
                   const aQuery:PPasLLMFloat=nil):TPasLLMFloatDynamicArray;
var QKV:TPasLLMFloatDynamicArray;
begin
 RequireSize(aQKV,(2*aKeyHeads*aKeyWidth)+(aValueHeads*aValueWidth),'delta QKV');
 RequireSize(aZ,aValueHeads*aValueWidth,'delta output gate');
 RequireSize(aAlpha,aValueHeads,'delta step');
 RequireSize(aBeta,aValueHeads,'delta update');
 QKV:=copy(aQKV);
 Convolve(QKV,aState.History,aState.Conv,aKernel);
 SetLength(QKV,length(QKV)+(2*aValueHeads));
 PrepareDeltaRow(pointer(QKV),pointer(aAlpha),pointer(aBeta),aQuery,aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aState);
 result:=AdvanceDeltaRows(aWeights,aDevice,QKV,pointer(aZ),aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,1,
                          aEpsilon,aState,aSigmoidGate);
end;

function PasLLMQwenDelta(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                         const aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;
                         const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;
                         const aSigmoidGate:boolean):TPasLLMFloatDynamicArray;
var QKV,Z,Alpha,Beta,Core:TPasLLMFloatDynamicArray;
    Device:TPasLLMBackendGPU;
begin

 PrepareDelta(aWeights,aPrefix,aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel,aState);
 Device:=aWeights.DeviceForLayer(aPrefix);
 if assigned(Device) and DeviceDelta(aWeights,Device,aPrefix,aInput,aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,
                                     aKernel,aEpsilon,aState,aSigmoidGate,result) then begin
  exit;
 end;

 // Project all gates from the same input before advancing the history.
 aWeights.LinearPair(aPrefix+'in_proj_qkv.weight',aPrefix+'in_proj_z.weight',aInput,length(aInput),QKV,Z);
 aWeights.LinearPair(aPrefix+'in_proj_a.weight',aPrefix+'in_proj_b.weight',aInput,length(aInput),Alpha,Beta);
 Core:=DeltaCore(aWeights,Device,QKV,Z,Alpha,Beta,aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel,aEpsilon,aState,aSigmoidGate);
 result:=aWeights.Linear(aPrefix+'out_proj.weight',Core);

end;

// The projected input stays immutable while workers fill disjoint rows of a bounded staging buffer.
type TPasLLMDeltaWindow=record
      State:TPasLLMQwenDeltaState;
      QKV,Alpha,Beta,Prepared,Queries:PPasLLMFloatArray;
      First,Channels,Stride,Kernel:TPasLLMInt32;
      KeyHeads,ValueHeads,KeyWidth,ValueWidth:TPasLLMInt32;
     end;
     PPasLLMDeltaWindow=^TPasLLMDeltaWindow;

// Each convolution reads directly from the preceding projected rows, including across block boundaries.
procedure PrepareWindowRange(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                             const aFromIndex,aToIndex:TPasMPNativeInt);
var Job:PPasLLMDeltaWindow;
    Row:PPasLLMFloatArray;
    Query:PPasLLMFloat;
    Index,Position,Channel,Tap,Base,FirstTap:TPasLLMInt32;
    Source:TPasLLMSizeInt;
    Sum:TPasLLMFloat;
begin
 Job:=aData;
 Query:=nil;
 for Index:=aFromIndex to aToIndex do begin
  Position:=Job^.First+Index;
  Row:=@Job^.Prepared^[Index*Job^.Stride];

  // The missing taps at the left edge multiply zero. Keep the scalar accumulation order.
  FirstTap:=max(0,Job^.Kernel-1-Position);
  Source:=TPasLLMSizeInt(Position+1-Job^.Kernel+FirstTap)*Job^.Channels;
  for Channel:=0 to Job^.Channels-1 do begin
   Base:=Channel*Job^.Kernel;
   Sum:=0.0;
   for Tap:=FirstTap to Job^.Kernel-1 do begin
    Sum:=Sum+(Job^.QKV^[Source+((Tap-FirstTap)*Job^.Channels)+Channel]*Job^.State.Conv[Base+Tap]);
   end;
   Row^[Channel]:=Sum*Sigmoid(Sum);
  end;

  // The refiner's query array uses global window offsets.
  if assigned(Job^.Queries) then begin
   Query:=@Job^.Queries^[(TPasLLMSizeInt(Position)*Job^.KeyHeads)*Job^.KeyWidth];
  end;
  Base:=Position*Job^.ValueHeads;
  PrepareDeltaRow(Row,@Job^.Alpha^[Base],@Job^.Beta^[Base],Query,Job^.KeyHeads,Job^.ValueHeads,
                  Job^.KeyWidth,Job^.ValueWidth,Job^.State);
 end;
end;

// Project all positions together. Complete windows start at zero and need no per-row state snapshots.
function PasLLMQwenDeltaRows(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;const aInput:TPasLLMFloatDynamicArray;
                             const aWidth,aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel:TPasLLMInt32;
                             const aEpsilon:TPasLLMFloat;var aState:TPasLLMQwenDeltaState;
                             const aSigmoidGate:boolean;const aLayer:TPasLLMInt32;
                             const aAfterRow:TPasLLMQwenDeltaRowEvent;
                             const aQueries:PPasLLMFloatDynamicArray;
                             const aWholeWindow:boolean):TPasLLMFloatDynamicArray;
var QKV,Z,Alpha,Beta,Core,Gated:TPasLLMFloatDynamicArray;
    Query:PPasLLMFloat;
    Channels,Values,Positions,Position:TPasLLMInt32;
    Device:TPasLLMBackendGPU;

 // Cap scratch space independently of the song length. Only the recurrent matrix crosses dispatches.
 procedure AdvanceWindow;
 const BlockRows=256;
 var Job:TPasLLMDeltaWindow;
     Prepared:TPasLLMFloatDynamicArray;
     Pool:TPasMP;
     Count,Channel,Tap:TPasLLMInt32;
 begin
  Job.State:=aState;
  Job.QKV:=pointer(QKV);
  Job.Alpha:=pointer(Alpha);
  Job.Beta:=pointer(Beta);
  Job.Queries:=nil;
  if assigned(aQueries) then begin
   Job.Queries:=pointer(aQueries^);
  end;
  Job.KeyHeads:=aKeyHeads;
  Job.ValueHeads:=aValueHeads;
  Job.KeyWidth:=aKeyWidth;
  Job.ValueWidth:=aValueWidth;
  Job.Channels:=Channels;
  Job.Stride:=Channels+(2*aValueHeads);
  Job.Kernel:=aKernel;
  Pool:=aWeights.HostPool;
  Job.First:=0;
  while Job.First<Positions do begin

   // Convolution, normalization and gates are independent across the projected rows.
   Count:=min(BlockRows,Positions-Job.First);
   SetLength(Prepared,Count*Job.Stride);
   Job.Prepared:=pointer(Prepared);
   if assigned(Pool) and (Count>1) then begin
    {$if declared(PasMPStaticRanges)}
    Pool.ParallelForStatic(@Job,0,Count-1,PrepareWindowRange);
    {$else}
    Pool.Invoke(Pool.ParallelFor(@Job,0,Count-1,PrepareWindowRange,1,PasMPDefaultDepth,nil,0,0,0,false));
    {$ifend}
   end else begin
    PrepareWindowRange(nil,0,@Job,0,Count-1);
   end;

   // Submit a single ordered recurrence and read back the complete block.
   Core:=AdvanceDeltaRows(aWeights,Device,Prepared,@Z[TPasLLMSizeInt(Job.First)*Values],
                          aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,Count,aEpsilon,aState,aSigmoidGate);
   Move(Core[0],Gated[TPasLLMSizeInt(Job.First)*Values],length(Core)*SizeOf(TPasLLMFloat));
   inc(Job.First,Count);
  end;

  // Preserve the rolling history for callers continuing after the window.
  SetLength(aState.History,length(aState.Conv));
  for Channel:=0 to Channels-1 do begin
   for Tap:=max(0,aKernel-Positions) to aKernel-1 do begin
    aState.History[(Channel*aKernel)+Tap]:=QKV[(TPasLLMSizeInt(Positions-aKernel+Tap)*Channels)+Channel];
   end;
  end;
 end;

begin

 PrepareDelta(aWeights,aPrefix,aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel,aState);
 Channels:=(2*aKeyHeads*aKeyWidth)+(aValueHeads*aValueWidth);
 Values:=aValueHeads*aValueWidth;
 Positions:=length(aInput) div aWidth;
 aWeights.LinearPair(aPrefix+'in_proj_qkv.weight',aPrefix+'in_proj_z.weight',aInput,aWidth,QKV,Z);
 aWeights.LinearPair(aPrefix+'in_proj_a.weight',aPrefix+'in_proj_b.weight',aInput,aWidth,Alpha,Beta);
 RequireSize(QKV,TPasLLMInt64(Positions)*Channels,'delta QKV rows');
 RequireSize(Z,TPasLLMInt64(Positions)*Values,'delta output gate rows');
 RequireSize(Alpha,TPasLLMInt64(Positions)*aValueHeads,'delta step rows');
 RequireSize(Beta,TPasLLMInt64(Positions)*aValueHeads,'delta update rows');

 // A device step may hold the current convolution history, the host continues from it.
 aWeights.ReleaseState(aState.History,true);
 Device:=aWeights.DeviceForLayer(aPrefix);
 SetLength(Gated,TPasLLMSizeInt(Positions)*Values);
 Query:=nil;
 if assigned(aQueries) then begin
  SetLength(aQueries^,(TPasLLMSizeInt(Positions)*aKeyHeads)*aKeyWidth);
 end;
 if aWholeWindow and (Positions>1) and (not assigned(aAfterRow)) and (not assigned(aState.History)) then begin
  AdvanceWindow;
 end else begin
  for Position:=0 to Positions-1 do begin
   if assigned(aQueries) then begin
    Query:=@aQueries^[(Position*aKeyHeads)*aKeyWidth];
   end;
   Core:=DeltaCore(aWeights,Device,copy(QKV,Position*Channels,Channels),copy(Z,Position*Values,Values),
                   copy(Alpha,Position*aValueHeads,aValueHeads),copy(Beta,Position*aValueHeads,aValueHeads),
                   aKeyHeads,aValueHeads,aKeyWidth,aValueWidth,aKernel,aEpsilon,aState,aSigmoidGate,Query);
   Move(Core[0],Gated[Position*Values],Values*SizeOf(TPasLLMFloat));
   if assigned(aAfterRow) then begin
    aAfterRow(Position,aLayer);
   end;
  end;
 end;
 result:=aWeights.LinearRows(aPrefix+'out_proj.weight',Gated,Values);

end;

// Retain the largest scores in a min-heap. Ties prefer the lower input index.
function PasLLMQwenTopIndices(const aScores:TPasLLMFloatDynamicArray;const aK:TPasLLMInt32):TPasLLMInt32DynamicArray;
var Index,Slot,Parent,Child,Count,Item:TPasLLMInt32;

 function Worse(const aLeft,aRight:TPasLLMInt32):boolean;
 begin
  result:=(aScores[aLeft]<aScores[aRight]) or ((aScores[aLeft]=aScores[aRight]) and (aLeft>aRight));
 end;

begin

 if aK<1 then begin
  raise ERangeError.Create('Qwen top-k selection requires a positive budget');
 end;
 result:=nil;
 SetLength(result,min(length(aScores),aK));
 Count:=0;
 for Index:=0 to length(aScores)-1 do begin

  if Count<length(result) then begin
   Slot:=Count;
   inc(Count);
   while Slot>0 do begin
    Parent:=(Slot-1) div 2;
    if not Worse(Index,result[Parent]) then begin
     break;
    end;
    result[Slot]:=result[Parent];
    Slot:=Parent;
   end;
   result[Slot]:=Index;

  end else if Worse(result[0],Index) then begin
   Slot:=0;
   while ((2*Slot)+1)<Count do begin
    Child:=(2*Slot)+1;
    if ((Child+1)<Count) and Worse(result[Child+1],result[Child]) then begin
     inc(Child);
    end;
    Item:=result[Child];
    if not Worse(Item,Index) then begin
     break;
    end;
    result[Slot]:=Item;
    Slot:=Child;
   end;
   result[Slot]:=Index;
  end;

 end;

end;

// Submit the resident slices together when a layer cannot keep all its experts in device memory.
function TrySelectedQwenExperts(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;
                               const aInput,aRouter:TPasLLMFloatDynamicArray;const aChosen:TPasLLMInt32DynamicArray;
                               const aSum:TPasLLMFloat;out aOutput:TPasLLMFloatDynamicArray):boolean;
type TPasLLMQwenSelectedExpert=record
      Gate:TPasLLMPackedMatrix;
      Up:TPasLLMPackedMatrix;
      Down:TPasLLMPackedMatrix;
      Offset:TPasLLMInt32;
     end;
     PPasLLMQwenSelectedExpert=^TPasLLMQwenSelectedExpert;
     TPasLLMQwenSelectedExperts=array of TPasLLMQwenSelectedExpert;
var Experts:TPasLLMQwenSelectedExperts;
    Expert:PPasLLMQwenSelectedExpert;
    GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Input,Gate,Up,Down,Factors:TPasLLMGPUBuffer;
    Scale,SharedGate:TPasLLMFloatDynamicArray;
    Slot,Index,Width,Count,Inner,Tiles:TPasLLMInt32;
    Limit:TPasLLMUInt64;
    Suffix:string;
    Factor:TPasLLMFloat;
    Project:TPasLLMGPUKernel;
begin

 result:=false;
 GPU:=aWeights.DeviceForLayer(aPrefix);
 if not assigned(GPU) then begin
  exit;
 end;
 Context:=GPU.GPUContext;
 Width:=length(aInput);
 Count:=length(aChosen)+1;
 Limit:=min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange) div sizeof(TPasLLMFloat);
 Limit:=min(Limit,TPasLLMUInt64(high(TPasLLMInt32)));
 if (Count>65535) or ((TPasLLMUInt64(Count)*max(Width,3))>Limit) then begin
  exit;
 end;

 Context.Lock.Acquire;
 try

  // The final slot is the shared expert. Its intermediate width may differ from the routed ones.
  SetLength(Experts,Count);
  SetLength(Scale,Count*3);
  Tiles:=0;
  Inner:=0;
  for Slot:=0 to Count-1 do begin
   Expert:=@Experts[Slot];
   if Slot<length(aChosen) then begin
    Suffix:='_exps.weight#'+IntToStr(aChosen[Slot]);
    Scale[(Slot*3)+2]:=aRouter[aChosen[Slot]]/aSum;
   end else begin
    Suffix:='_shexp.weight';
   end;
   Scale[(Slot*3)+1]:=1.0;
   Expert^.Gate:=aWeights.CachedMatrix(aPrefix+'gate'+Suffix);
   Expert^.Up:=aWeights.CachedMatrix(aPrefix+'up'+Suffix);
   Expert^.Down:=aWeights.CachedMatrix(aPrefix+'down'+Suffix);
   if (not assigned(Expert^.Gate)) or (not assigned(Expert^.Up)) or (not assigned(Expert^.Down)) then begin
    exit;
   end;
   if (Expert^.Gate.Width<>Width) or (Expert^.Up.Width<>Width) or (Expert^.Up.Rows<>Expert^.Gate.Rows) or
      (Expert^.Down.Width<>Expert^.Gate.Rows) or (Expert^.Down.Rows<>Width) or ((Expert^.Gate.Rows mod 4)<>0) or
      ((TPasLLMUInt64(Inner)+TPasLLMUInt32(Expert^.Gate.Rows))>Limit) then begin
    exit;
   end;
   Expert^.Offset:=Inner;
   inc(Inner,Expert^.Gate.Rows);
   inc(Tiles,length(Expert^.Gate.Tiles)+length(Expert^.Up.Tiles)+length(Expert^.Down.Tiles));
  end;

  // Use exactly the host router's selection order and normalization, including the independent shared gate.
  SharedGate:=aWeights.Read(aPrefix+'gate_inp_shexp.weight');
  RequireSize(SharedGate,Width,'shared expert gate');
  Factor:=0.0;
  for Index:=0 to Width-1 do begin
   Factor:=Factor+(SharedGate[Index]*aInput[Index]);
  end;
  Scale[(Count*3)-1]:=Sigmoid(Factor);
  Gate:=aWeights.Scratch(Context,0,Inner,true);
  Up:=aWeights.Scratch(Context,1,Inner,true);
  Down:=aWeights.Scratch(Context,2,Width*Count,true);
  if (not assigned(Gate)) or (not assigned(Up)) or (not assigned(Down)) or (not aWeights.TryPrepareReadback(Context,Width)) then begin
   exit;
  end;
  Input:=aWeights.UploadVector(Context,0,aInput,true);
  Factors:=aWeights.UploadVector(Context,1,Scale,true);
  if (not assigned(Input)) or (not assigned(Factors)) then begin
   exit;
  end;

  // Independent gate and up projections write disjoint slices of one activation batch.
  Project:=Context.GetKernel('ggufvector',['slicedInput'],[1]);
  GPU.BeginKernelBatch;
  try
   for Slot:=0 to Count-1 do begin
    Expert:=@Experts[Slot];
    Expert^.Gate.RecordProjection(GPU,Expert^.Gate.ProjectionKernel(Context),Input,Gate,Expert^.Offset,false);
    Expert^.Up.RecordProjection(GPU,Expert^.Up.ProjectionKernel(Context),Input,Up,Expert^.Offset,Slot=(Count-1));
   end;
   GPU.RecordKernel(Context.GetKernel('gated',[],[]),[Gate,Up,Gate],
                    ['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2'],
                    [1,Inner,1,1,1,1,1,1],min(65535,1+((Inner-1) div 256)));
   for Slot:=0 to Count-1 do begin
    Expert:=@Experts[Slot];
    Expert^.Down.RecordProjection(GPU,Project,Gate,Down,Slot*Width,Slot=(Count-1),Expert^.Offset);
   end;
   GPU.RecordKernel(Context.GetKernel('inklingexpert',['mixExperts'],[1]),[Down,Factors,aWeights.VectorOutput],
                    ['width','experts'],[Width,Count],min(65535,1+((Width-1) div 256)));
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

  SetLength(aOutput,Width);
  Context.ReadBuffer(aWeights.VectorOutput,0,pointer(aOutput),Width*sizeof(TPasLLMFloat));
  aWeights.CountResident(Tiles);
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

function PasLLMQwenExperts(const aWeights:TPasLLMLanguageWeights;const aHF,aGG:string;const aInput:TPasLLMFloatDynamicArray;
                           const aExperts,aTop:TPasLLMInt32;const aNormTop,aBatchRouted:boolean):TPasLLMFloatDynamicArray;
var Router,Gate,Up,Down,GateUp,SharedGate:TPasLLMFloatDynamicArray;
    DownRows:TPasLLMFloatDynamicArrayDynamicArray;
    Chosen:TPasLLMInt32DynamicArray;
    Index,Slot,Expert:TPasLLMInt32;
    Maximum,Sum,Factor:TPasLLMFloat;
    Target:PPasLLMFloat;
    Separate:boolean;

 function Name(const aHFName,aGGName:string):string;
 begin
  if aWeights.GGUF then begin
   result:=aGGName;
  end else begin
   result:=aHFName;
  end;
 end;

 function Activate(const aGate,aUp:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
 begin
  RequireSize(aUp,length(aGate),'expert gate/up');
  result:=nil;
  SetLength(result,length(aGate));
  aWeights.Activate(pointer(result),length(result),TPasLLMActivation.SwiGLU,0.0,pointer(aGate),pointer(aUp));
 end;

 // The selected expert banks share a gate/up pass and a down pass. The router order stays unchanged.
 function HostExperts(out aDownRows:TPasLLMFloatDynamicArrayDynamicArray):boolean;
 var Inputs,Products:TPasLLMFloatDynamicArrayDynamicArray;
     Rank,Count,Width:TPasLLMInt32;
 begin

  result:=false;
  Count:=length(Chosen);
  if (not aWeights.GGUF) or (Count<1) then begin
   exit;
  end;
  if Separate then begin
   if not aWeights.TryHostBatch([aGG+'gate_exps.weight',aGG+'up_exps.weight'],[aInput],length(aInput),Chosen,Products) then begin
    exit;
   end;
  end else if not aWeights.TryHostBatch([aGG+'gate_up_exps.weight'],[aInput],length(aInput),Chosen,Products) then begin
   exit;
  end;

  // Packed gates have the two halves in one row. The separate banks have one row per expert each.
  Width:=length(Products[0]);
  if not Separate then begin
   if odd(Width) then begin
    raise EArgumentException.Create('Invalid Qwen packed expert gate');
   end;
   Width:=Width div 2;
  end;
  SetLength(Inputs,Count);
  for Rank:=0 to Count-1 do begin
   if Separate then begin
    Inputs[Rank]:=Activate(Products[Rank],Products[Count+Rank]);
   end else begin
    SetLength(Inputs[Rank],Width);
    aWeights.Activate(pointer(Inputs[Rank]),Width,TPasLLMActivation.SwiGLU,0.0,pointer(Products[Rank]),@Products[Rank][Width]);
   end;
  end;
  result:=aWeights.TryHostBatch([aGG+'down_exps.weight'],Inputs,Width,Chosen,aDownRows);

 end;

 // Keep gate, up and SwiGLU on the device when all three matrices of this expert are resident.
 function SeparateExpert(const aGate,aUp,aDown:string;const aExpert:TPasLLMInt32):TPasLLMFloatDynamicArray;
 var Suffix:string;
     GateValues,UpValues:TPasLLMFloatDynamicArray;
 begin

  if assigned(aWeights.DeviceForLayer(aGate)) then begin
   if aExpert>=0 then begin
    Suffix:='#'+IntToStr(aExpert);
   end else begin
    Suffix:='';
   end;
   if aWeights.TryGatedMLP(aGate+Suffix,aUp+Suffix,aDown+Suffix,aInput,result) then begin
    exit;
   end;
  end;

  if aExpert<0 then begin
   aWeights.LinearPair(aGate,aUp,aInput,length(aInput),GateValues,UpValues);
  end else begin
   GateValues:=aWeights.Linear(aGate,aInput,aExpert);
   UpValues:=aWeights.Linear(aUp,aInput,aExpert);
  end;
  result:=aWeights.Linear(aDown,Activate(GateValues,UpValues),aExpert);

 end;

begin

 // Normalize the routed expert weights over the selected set when the checkpoint requests it.
 Router:=aWeights.Linear(Name(aHF+'gate.weight',aGG+'gate_inp.weight'),aInput);
 RequireSize(Router,aExperts,'expert router');
 Chosen:=PasLLMQwenTopIndices(Router,aTop);
 Maximum:=MaxValue(Router);
 aWeights.Activate(pointer(Router),length(Router),TPasLLMActivation.ShiftedExp,Maximum);
 Sum:=0.0;
 for Index:=0 to length(Router)-1 do begin
  Sum:=Sum+Router[Index];
 end;
 if aNormTop then begin
  Sum:=0.0;
  for Slot:=0 to length(Chosen)-1 do begin
   Sum:=Sum+Router[Chosen[Slot]];
  end;
 end;

 // Read and evaluate only the experts chosen for this token.
 Separate:=aWeights.GGUF and (not aWeights.Has(aGG+'gate_up_exps.weight'));
 if aBatchRouted and Separate and TrySelectedQwenExperts(aWeights,aGG,aInput,Router,Chosen,Sum,result) then begin
  exit;
 end;
 if not HostExperts(DownRows) then begin
  DownRows:=nil;
 end;
 result:=nil;
 SetLength(result,length(aInput));
 FillChar(result[0],length(aInput)*SizeOf(TPasLLMFloat),0);
 for Slot:=0 to length(Chosen)-1 do begin
  Expert:=Chosen[Slot];
  if assigned(DownRows) then begin
   Down:=DownRows[Slot];
  end else if Separate then begin
   Down:=SeparateExpert(aGG+'gate_exps.weight',aGG+'up_exps.weight',aGG+'down_exps.weight',Expert);
  end else begin
   GateUp:=aWeights.Linear(Name(aHF+'experts.gate_up_proj',aGG+'gate_up_exps.weight'),aInput,Expert);
   if odd(length(GateUp)) then begin
    raise EArgumentException.Create('Invalid Qwen packed expert gate');
   end;
   Index:=length(GateUp) div 2;
   Gate:=copy(GateUp,0,Index);
   Up:=copy(GateUp,Index,Index);
   Down:=aWeights.Linear(Name(aHF+'experts.down_proj',aGG+'down_exps.weight'),Activate(Gate,Up),Expert);
  end;

  RequireSize(Down,length(aInput),'expert down');
  Factor:=Router[Expert]/Sum;
  for Index:=0 to length(aInput)-1 do begin
   Target:=@result[Index];
   Target^:=Target^+(Factor*Down[Index]);
  end;
 end;

 // The shared expert is gated independently of the routed top-k softmax.
 Down:=SeparateExpert(Name(aHF+'shared_expert.gate_proj.weight',aGG+'gate_shexp.weight'),
                      Name(aHF+'shared_expert.up_proj.weight',aGG+'up_shexp.weight'),
                      Name(aHF+'shared_expert.down_proj.weight',aGG+'down_shexp.weight'),-1);
 RequireSize(Down,length(aInput),'shared expert down');
 SharedGate:=aWeights.Read(Name(aHF+'shared_expert_gate.weight',aGG+'gate_inp_shexp.weight'));
 RequireSize(SharedGate,length(aInput),'shared expert gate');
 Factor:=0.0;
 for Index:=0 to length(aInput)-1 do begin
  Factor:=Factor+(SharedGate[Index]*aInput[Index]);
 end;
 Factor:=Sigmoid(Factor);
 for Index:=0 to length(aInput)-1 do begin
  Target:=@result[Index];
  Target^:=Target^+(Factor*Down[Index]);
 end;

end;

{ TPasLLMQwenHybridDecoder }

constructor TPasLLMQwenHybridDecoder.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
var Rope:TPasJSONItemObject;
    Sections,Types:TPasJSONItemArray;
    Count,Index,Interval:TPasLLMInt32;
    Theta,Fraction:TPasLLMDouble;
    Item:PPasLLMQwenLayerState;
    Name:string;
begin

 inherited Create(aWeights,aConfig);

 fWidth:=TPasJSON.GetInt64(fConfig.Properties['hidden_size']);
 fHeads:=TPasJSON.GetInt64(fConfig.Properties['num_attention_heads']);
 fKVHeads:=TPasJSON.GetInt64(fConfig.Properties['num_key_value_heads']);
 fHeadWidth:=TPasJSON.GetInt64(fConfig.Properties['head_dim']);
 fKeyHeads:=TPasJSON.GetInt64(fConfig.Properties['linear_num_key_heads']);
 fValueHeads:=TPasJSON.GetInt64(fConfig.Properties['linear_num_value_heads']);
 fKeyWidth:=TPasJSON.GetInt64(fConfig.Properties['linear_key_head_dim']);
 fValueWidth:=TPasJSON.GetInt64(fConfig.Properties['linear_value_head_dim']);
 fKernel:=TPasJSON.GetInt64(fConfig.Properties['linear_conv_kernel_dim']);
 fExperts:=TPasJSON.GetInt64(fConfig.Properties['num_experts']);
 fTop:=TPasJSON.GetInt64(fConfig.Properties['num_experts_per_tok']);
 if ((fExperts<0) or (fTop<0)) or ((fTop>fExperts) or ((fExperts>0) and (fTop=0))) then begin
  raise ERangeError.Create('Invalid Qwen expert counts');
 end;
 if (TPasJSON.GetString(fRootConfig.Properties['model_type'])='qwen3_5_moe') and (fExperts=0) then begin
  raise ERangeError.Create('Missing Qwen MoE expert count');
 end;
 fEpsilon:=TPasJSON.GetNumber(fConfig.Properties['rms_norm_eps'],1.0e-6);
 Count:=TPasJSON.GetInt64(fConfig.Properties['num_hidden_layers']);
 Interval:=TPasJSON.GetInt64(fConfig.Properties['full_attention_interval'],4);

 if ((min(min(fHeads,fKVHeads),min(fHeadWidth,fWidth))<=0) or (min(Count,Interval)<=0)) or
    (((fHeads mod fKVHeads)<>0) or (fEpsilon<=0.0)) then begin
  raise ERangeError.Create('Invalid Qwen hybrid decoder dimensions');
 end;

 // The rotary frequencies use only the rotated prefix of each full-attention head.
 Rope:=fConfig.Properties['rope_parameters'] as TPasJSONItemObject;
 if not assigned(Rope) then begin
  Rope:=fConfig;
 end;
 Theta:=TPasJSON.GetNumber(Rope.Properties['rope_theta'],10000000.0);
 Fraction:=TPasJSON.GetNumber(Rope.Properties['partial_rotary_factor'],TPasJSON.GetNumber(fConfig.Properties['partial_rotary_factor'],0.25));
 fRotary:=trunc(fHeadWidth*Fraction);
 if ((fRotary<=0) or (fRotary>fHeadWidth)) or (((fRotary and 1)<>0) or (Theta<=0.0)) then begin
  raise ERangeError.Create('Invalid Qwen partial rotary dimensions');
 end;

 Sections:=Rope.Properties['mrope_section'] as TPasJSONItemArray;
 fSections[0]:=11;
 fSections[1]:=11;
 fSections[2]:=10;
 if assigned(Sections) then begin
  if Sections.Count<>3 then begin
   raise ERangeError.Create('Qwen multimodal RoPE requires three sections');
  end;
  for Index:=0 to 2 do begin
   fSections[Index]:=TPasJSON.GetInt64(Sections.Items[Index]);
  end;
 end;

 SetLength(fFrequency,fRotary div 2);
 for Index:=0 to length(fFrequency)-1 do begin
  fFrequency[Index]:=power(Theta,(-2.0*Index)/fRotary);
 end;

 Types:=fConfig.Properties['layer_types'] as TPasJSONItemArray;
 if assigned(Types) and (Types.Count<>Count) then begin
  raise ERangeError.Create('Qwen layer type count differs from its configured depth');
 end;

 SetLength(fLayers,Count);
 for Index:=0 to Count-1 do begin
  Item:=@fLayers[Index];
  Item^.Prefix:=('model.language_model.layers.'+IntToStr(Index))+'.';
  if assigned(Types) then begin
   Name:=string(TPasJSON.GetString(Types.Items[Index]));
   if (Name<>'linear_attention') and (Name<>'full_attention') then begin
    raise EArgumentException.Create('Unknown Qwen hybrid layer '+Name);
   end;
   Item^.IsDelta:=Name='linear_attention';
  end else begin
   Item^.IsDelta:=((Index+1) mod Interval)<>0;
  end;
 end;

end;

// Repeat a block of weight names, allocating separate recurrent and attention states for every visit.

// Each visit needs separate attention and recurrent state even when the weights are shared.
procedure TPasLLMQwenHybridDecoder.RepeatLayers(const aStart,aCount,aPasses:TPasLLMInt32;
                                               const aVisit:TPasLLMQwenLayerVisit);
var Layers:TPasLLMQwenLayerStates;
    Index,Source:TPasLLMInt32;
begin

 if (fLength<>0) or assigned(fVisit) or (not assigned(aVisit)) or fWeights.GGUF or (fExperts<>0) or
    (aStart<0) or (aCount<1) or (aCount>length(fLayers)) or (aStart>(length(fLayers)-aCount)) or
    (aPasses<1) or (aPasses>3) then begin
  raise EArgumentException.Create('Invalid repeated Qwen layer range');
 end;

 SetLength(Layers,length(fLayers)+((aPasses-1)*aCount));
 for Index:=0 to length(Layers)-1 do begin
  Source:=Index;
  if Index>=aStart then begin
   if Index<(aStart+(aCount*aPasses)) then begin
    Source:=aStart+((Index-aStart) mod aCount);
   end else begin
    dec(Source,(aPasses-1)*aCount);
   end;
  end;
  Layers[Index].Prefix:=fLayers[Source].Prefix;
  Layers[Index].IsDelta:=fLayers[Source].IsDelta;
 end;
 fLayers:=Layers;
 fVisit:=aVisit;

end;

destructor TPasLLMQwenHybridDecoder.Destroy;
var Index:TPasLLMInt32;
begin

 Reset;

 // The norm scales of the prompt blocks stay on the device across sequence resets.
 for Index:=0 to length(fLayers)-1 do begin
  fWeights.ReleaseState(fLayers[Index].BlockNorms);
 end;

 inherited Destroy;

end;

procedure PasLLMQwenResetDelta(const aWeights:TPasLLMLanguageWeights;var aState:TPasLLMQwenDeltaState);
begin

 if assigned(aState.Memory) then begin
  aWeights.ReleaseState(aState.Memory);
  aWeights.ReleaseState(aState.History);
  aWeights.ReleaseState(aState.DeviceParameters);
 end;
 aState.History:=nil;
 aState.Memory:=nil;
 aState.DeviceParameters:=nil;

end;

procedure TPasLLMQwenHybridDecoder.Reset;
var Index:TPasLLMInt32;
    Layer:PPasLLMQwenLayerState;
begin

 fLength:=0;
 for Index:=0 to length(fLayers)-1 do begin
  Layer:=@fLayers[Index];
  if assigned(Layer^.Keys) then begin
   fWeights.ReleaseState(Layer^.Keys);
   fWeights.ReleaseState(Layer^.Values);
  end;
  Layer^.Keys:=nil;
  Layer^.Values:=nil;
  PasLLMQwenResetDelta(fWeights,Layer^.Delta);
 end;

end;

function TPasLLMQwenHybridDecoder.CachedPositions:TPasLLMInt32;
begin
 result:=fLength;
end;

// The memory and the convolution history of every Gated DeltaNet layer, full attention keeps only its key/value rows.
function TPasLLMQwenHybridDecoder.States(const aFirst,aLast:TPasLLMInt32):TPasLLMLanguageStates;
var Index,Count:TPasLLMInt32;
    Layer:PPasLLMQwenLayerState;
begin

 Count:=0;
 for Index:=aFirst to aLast do begin
  if fLayers[Index].IsDelta then begin
   inc(Count,2);
  end;
 end;

 result:=nil;
 SetLength(result,Count);
 Count:=0;
 for Index:=aFirst to aLast do begin
  Layer:=@fLayers[Index];
  if Layer^.IsDelta then begin
   result[Count].Values:=Layer^.Delta.Memory;
   result[Count].Count:=length(Layer^.Delta.Memory);
   result[Count+1].Values:=Layer^.Delta.History;
   result[Count+1].Count:=length(Layer^.Delta.History);
   inc(Count,2);
  end;
 end;

end;

function TPasLLMQwenHybridDecoder.LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates;
begin
 result:=States(aLayer,aLayer);
end;

function TPasLLMQwenHybridDecoder.MutableStates:TPasLLMLanguageStates;
begin
 result:=States(0,length(fLayers)-1);
end;

procedure TPasLLMQwenHybridDecoder.CaptureDeltaRow(const aRow,aLayer:TPasLLMInt32);
begin
 CaptureVerifyStates(aRow,aLayer,LayerStates(aLayer));
end;

// Attention reads only the rows before the current position, the later rows are written again.
procedure TPasLLMQwenHybridDecoder.Truncate(const aPosition:TPasLLMInt32);
begin
 if (aPosition<0) or (aPosition>fLength) then begin
  raise ERangeError.Create('Qwen hybrid decoder cannot extend its cached prefix');
 end;
 fLength:=aPosition;
end;

// Read the residual norms of a layer and the query and key norms of full attention on first use.
procedure TPasLLMQwenHybridDecoder.LoadNorms(var aLayer:TPasLLMQwenLayerState);
var Prefix:string;
begin

 if length(aLayer.InputNorm)=0 then begin
  aLayer.InputNorm:=fWeights.Read(aLayer.Prefix+'input_layernorm.weight');
  aLayer.PostNorm:=fWeights.Read(aLayer.Prefix+'post_attention_layernorm.weight');
 end;
 RequireSize(aLayer.InputNorm,fWidth,'input norm');
 RequireSize(aLayer.PostNorm,fWidth,'post-attention norm');

 if not aLayer.IsDelta then begin
  Prefix:=aLayer.Prefix+'self_attn.';
  if length(aLayer.QueryNorm)=0 then begin
   aLayer.QueryNorm:=fWeights.Read(Prefix+'q_norm.weight');
   aLayer.KeyNorm:=fWeights.Read(Prefix+'k_norm.weight');
  end;
  RequireSize(aLayer.QueryNorm,fHeadWidth,'query norm');
  RequireSize(aLayer.KeyNorm,fHeadWidth,'key norm');
 end;

end;

// The sine and cosine of each rotated pair: all frequencies start on the temporal axis, interleaved image
// coordinates replace some of them.
function TPasLLMQwenHybridDecoder.RotaryTable(const aRoPE:TPasLLMLanguagePosition):TPasLLMFloatDynamicArray;
var Index,Axis:TPasLLMInt32;
    Angle:TPasLLMFloat;
begin

 result:=nil;
 SetLength(result,fRotary);
 for Index:=0 to length(fFrequency)-1 do begin
  Axis:=Index mod 3;
  if Index>=(3*fSections[Axis]) then begin
   Axis:=0;
  end;
  Angle:=aRoPE[Axis]*fFrequency[Index];
  result[Index*2]:=sin(Angle);
  result[(Index*2)+1]:=cos(Angle);
 end;

end;

// Grow both host caches to at least aRows rows, the rows written so far come back from the device first.
procedure TPasLLMQwenHybridDecoder.ReserveKV(var aLayer:TPasLLMQwenLayerState;const aRows:TPasLLMInt32);
var KVWidth,Capacity:TPasLLMInt32;
begin

 KVWidth:=fKVHeads*fHeadWidth;
 Capacity:=length(aLayer.Keys) div KVWidth;
 if Capacity<aRows then begin
  fWeights.ReleaseState(aLayer.Keys,true);
  fWeights.ReleaseState(aLayer.Values,true);
  Capacity:=max(aRows,max(16,Capacity+(Capacity div 2)));
  SetLength(aLayer.Keys,TPasLLMSizeInt(Capacity)*KVWidth);
  SetLength(aLayer.Values,TPasLLMSizeInt(Capacity)*KVWidth);
 end;

end;

procedure TPasLLMQwenHybridDecoder.RotateHeads(var aValues:TPasLLMFloatDynamicArray;const aHeads:TPasLLMInt32;const aTable:TPasLLMFloatDynamicArray);
var Group,Pair,Left,Right:TPasLLMInt32;
    First,Second,Sine,Cosine:TPasLLMFloat;
begin
 for Group:=0 to aHeads-1 do begin
  for Pair:=0 to (fRotary div 2)-1 do begin

   Left:=(Group*fHeadWidth)+Pair;
   Right:=Left+(fRotary div 2);
   First:=aValues[Left];
   Second:=aValues[Right];
   Sine:=aTable[Pair*2];
   Cosine:=aTable[(Pair*2)+1];

   aValues[Left]:=(First*Cosine)-(Second*Sine);
   aValues[Right]:=(Second*Cosine)+(First*Sine);

  end;
 end;
end;

// Normalize and rotate one projected query and key on the host, store the key and the value at aPosition and attend
// the cache up to it. The result is the gated attention output before the output projection.
function TPasLLMQwenHybridDecoder.AttentionRow(var aLayer:TPasLLMQwenLayerState;const aJoined,aKey,aValue,aTable:TPasLLMFloatDynamicArray;
                                              const aPosition:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Query,Key,Gate:TPasLLMFloatDynamicArray;
    Width,KVWidth,Head,Index:TPasLLMInt32;
begin

 Width:=fHeads*fHeadWidth;
 KVWidth:=fKVHeads*fHeadWidth;
 RequireSize(aJoined,2*Width,'interleaved query and gate');
 RequireSize(aKey,KVWidth,'keys');
 RequireSize(aValue,KVWidth,'values');

 // Each head owns a full query immediately followed by its sigmoid output gate.
 SetLength(Query,Width);
 SetLength(Gate,Width);
 for Head:=0 to fHeads-1 do begin
  Move(aJoined[(Head*2)*fHeadWidth],Query[Head*fHeadWidth],fHeadWidth*SizeOf(TPasLLMFloat));
  Move(aJoined[((Head*2)+1)*fHeadWidth],Gate[Head*fHeadWidth],fHeadWidth*SizeOf(TPasLLMFloat));
 end;

 Query:=Norm(Query,aLayer.QueryNorm,fEpsilon,true);
 Key:=Norm(aKey,aLayer.KeyNorm,fEpsilon,true);
 RotateHeads(Query,fHeads,aTable);
 RotateHeads(Key,fKVHeads,aTable);
 Move(Key[0],aLayer.Keys[aPosition*KVWidth],KVWidth*SizeOf(TPasLLMFloat));
 Move(aValue[0],aLayer.Values[aPosition*KVWidth],KVWidth*SizeOf(TPasLLMFloat));

 result:=fWeights.HostAttention(Query,aLayer.Keys,aLayer.Values,Width,KVWidth,fHeadWidth,aPosition);
 fWeights.Activate(pointer(Gate),Width,TPasLLMActivation.Sigmoid);
 for Index:=0 to Width-1 do begin
  result[Index]:=result[Index]*Gate[Index];
 end;

end;

function TPasLLMQwenHybridDecoder.Attention(var aLayer:TPasLLMQwenLayerState;const aInput:TPasLLMFloatDynamicArray;
                                           const aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition):TPasLLMFloatDynamicArray;
var Prefix:string;
    Joined,Key,Value,Table:TPasLLMFloatDynamicArray;
    Width,KVWidth:TPasLLMInt32;

 function DeviceAttention(out aResult:TPasLLMFloatDynamicArray):boolean;
 var GPU:TPasLLMBackendGPU;
     Context:TPasLLMGPUContext;
     Q,K,V,O:TPasLLMPackedMatrix;
     Raw,Queries,Attended,Keys,Values,Partials:TPasLLMGPUBuffer;
     Project,Prepare,Attend,Multiply:TPasLLMGPUKernel;
     Params:TPasLLMFloatDynamicArray;
     Offset:TPasLLMUInt32;
 begin

  result:=false;
  GPU:=fWeights.DeviceForLayer(Prefix);
  if (not assigned(GPU)) or (fHeadWidth>384) or (TPasLLMUInt64(aPosition+1)*TPasLLMUInt32(KVWidth)>high(TPasLLMUInt32)) then begin
   exit;
  end;
  Q:=fWeights.CachedMatrix(Prefix+'q_proj.weight');
  K:=fWeights.CachedMatrix(Prefix+'k_proj.weight');
  V:=fWeights.CachedMatrix(Prefix+'v_proj.weight');
  O:=fWeights.CachedMatrix(Prefix+'o_proj.weight');
  if (not assigned(Q)) or (not assigned(K)) or (not assigned(V)) or (not assigned(O)) then begin
   exit;
  end;
  if (Q.Width<>length(aInput)) or (K.Width<>Q.Width) or (V.Width<>Q.Width) or (Q.Rows<>2*Width) or
     (K.Rows<>KVWidth) or (V.Rows<>KVWidth) or (O.Width<>Width) or (O.Rows<>Q.Width) then begin
   exit;
  end;

  Context:=GPU.GPUContext;
  Context.Lock.Acquire;
  try
   Keys:=fWeights.StateBuffer(Context,aLayer.Keys);
   Values:=fWeights.StateBuffer(Context,aLayer.Values);
   if (not assigned(Keys)) or (not assigned(Values)) then begin
    exit;
   end;

   // Append the rotary table and both norm weights after the vector read by Q, K and V.
   SetLength(Params,Q.Width+fRotary+(2*fHeadWidth));
   Move(aInput[0],Params[0],Q.Width*SizeOf(TPasLLMFloat));
   if fRotary>0 then begin
    Move(Table[0],Params[Q.Width],fRotary*SizeOf(TPasLLMFloat));
   end;
   Move(aLayer.QueryNorm[0],Params[Q.Width+fRotary],fHeadWidth*SizeOf(TPasLLMFloat));
   Move(aLayer.KeyNorm[0],Params[(Q.Width+fRotary)+fHeadWidth],fHeadWidth*SizeOf(TPasLLMFloat));
   SetLength(aResult,O.Rows);
   fWeights.PrepareVectors(Context,Params,aResult);
   Raw:=fWeights.Scratch(Context,0,Q.Rows+K.Rows);
   Queries:=fWeights.Scratch(Context,1,2*Width);
   Attended:=fWeights.Scratch(Context,2,Width);
   Partials:=fWeights.AttentionTiles(Context,aPosition+1,fHeadWidth,fHeads);
   Offset:=TPasLLMUInt32(aPosition)*TPasLLMUInt32(KVWidth);
   Project:=Context.GetKernel('ggufvector',[],[]);
   Prepare:=Context.GetKernel('qwenattentionprep',[],[]);
   Attend:=Context.GetKernel('attention',[],[]);
   Multiply:=Context.GetKernel('gated',['activation'],[8]);

   GPU.BeginKernelBatch;
   try
    Q.RecordProjection(GPU,Project,fWeights.VectorInput,Raw);
    K.RecordProjection(GPU,Project,fWeights.VectorInput,Raw,Q.Rows);
    V.RecordProjection(GPU,Project,fWeights.VectorInput,Values,Offset);
    GPU.RecordKernel(Prepare,[Raw,fWeights.VectorInput,Queries,Keys],['heads','width','rotary','tableOffset','keyOffset','epsilon'],
                     [fHeads,fHeadWidth,fRotary,Q.Width,Offset,PPasLLMUInt32(@fEpsilon)^],fHeads+fKVHeads);

    if assigned(Partials) then begin
     PasLLMRecordAttentionTiles(GPU,Queries,Keys,Values,Attended,Partials,aPosition+1,fHeadWidth,fHeads,fKVHeads,0);
    end else begin
     GPU.RecordKernel(Attend,[Queries,Keys,Values,Attended],
                      ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','causal','columns','qStride','kStride','vStride','yStride'],
                      [fHeadWidth,fHeads,fKVHeads,aPosition,aPosition+1,1,1,Width,KVWidth,KVWidth,Width],fHeads,1,(fHeadWidth+255) div 256);
    end;
    GPU.RecordKernel(Multiply,[Attended,Queries,Attended],['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2','bOffset'],
                     [1,Width,1,1,1,1,1,1,Width],(Width+255) div 256);
    O.RecordProjection(GPU,Project,Attended,fWeights.VectorOutput);
   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);

   Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aResult),length(aResult)*SizeOf(TPasLLMFloat));
   fWeights.CountResident(length(Q.Tiles)+length(K.Tiles)+length(V.Tiles)+length(O.Tiles));
   result:=true;
  finally
   Context.Lock.Release;
  end;

 end;

begin

 Prefix:=aLayer.Prefix+'self_attn.';
 Width:=fHeads*fHeadWidth;
 KVWidth:=fKVHeads*fHeadWidth;
 LoadNorms(aLayer);
 Table:=RotaryTable(aRoPE);
 ReserveKV(aLayer,aPosition+1);

 if DeviceAttention(result) then begin
  exit;
 end;
 // A partial device allocation may fall back to the host at the new capacity.
 fWeights.ReleaseState(aLayer.Keys,true);
 fWeights.ReleaseState(aLayer.Values,true);

 fWeights.LinearQKV(Prefix+'q_proj.weight',Prefix+'k_proj.weight',Prefix+'v_proj.weight',aInput,fWidth,Joined,Key,Value);
 result:=fWeights.Linear(Prefix+'o_proj.weight',AttentionRow(aLayer,Joined,Key,Value,Table,aPosition));

end;

// Project the queries, keys and values of all positions of a prompt block together on the host, then normalize,
// rotate, store and attend them position by position.
function TPasLLMQwenHybridDecoder.PromptAttention(var aLayer:TPasLLMQwenLayerState;const aInput:TPasLLMFloatDynamicArray;
                                                 const aPositions,aRoPE:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Prefix:string;
    Joined,Key,Value,Output,Row:TPasLLMFloatDynamicArray;
    Width,KVWidth,Position,Axis:TPasLLMInt32;
    Rope:TPasLLMLanguagePosition;
begin

 Prefix:=aLayer.Prefix+'self_attn.';
 Width:=fHeads*fHeadWidth;
 KVWidth:=fKVHeads*fHeadWidth;
 LoadNorms(aLayer);
 fWeights.LinearQKV(Prefix+'q_proj.weight',Prefix+'k_proj.weight',Prefix+'v_proj.weight',aInput,fWidth,Joined,Key,Value);
 RequireSize(Joined,TPasLLMInt64(aPositions)*(2*Width),'interleaved query and gate rows');
 RequireSize(Key,TPasLLMInt64(aPositions)*KVWidth,'key rows');
 RequireSize(Value,TPasLLMInt64(aPositions)*KVWidth,'value rows');

 // The rows written so far come back from the device before the host appends the block.
 ReserveKV(aLayer,fLength+aPositions);
 fWeights.ReleaseState(aLayer.Keys,true);
 fWeights.ReleaseState(aLayer.Values,true);

 SetLength(Output,TPasLLMSizeInt(aPositions)*Width);
 for Position:=0 to aPositions-1 do begin
  for Axis:=0 to length(Rope)-1 do begin
   Rope[Axis]:=aRoPE+Position;
  end;
  Row:=AttentionRow(aLayer,copy(Joined,Position*(2*Width),2*Width),copy(Key,Position*KVWidth,KVWidth),
                    copy(Value,Position*KVWidth,KVWidth),RotaryTable(Rope),fLength+Position);
  Move(Row[0],Output[Position*Width],Width*SizeOf(TPasLLMFloat));
 end;
 result:=fWeights.LinearRows(Prefix+'o_proj.weight',Output,Width);

end;

// Apply the same dense SwiGLU projection in hybrid and hyper-connected Qwen blocks.
function PasLLMQwenDenseMLP(const aWeights:TPasLLMLanguageWeights;const aPrefix:string;
                            const aInput:TPasLLMFloatDynamicArray;const aPositions:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Gate,Up:TPasLLMFloatDynamicArray;
    Width:TPasLLMInt32;
begin

 if (aPositions<1) or (length(aInput)=0) or ((length(aInput) mod aPositions)<>0) then begin
  raise EArgumentException.Create('Invalid Qwen dense MLP rows');
 end;
 if aWeights.TryGatedMLP(aPrefix,aInput,result,aPositions) then begin
  exit;
 end;

 Width:=length(aInput) div aPositions;
 aWeights.LinearPair(aPrefix+'gate_proj.weight',aPrefix+'up_proj.weight',aInput,Width,Gate,Up);
 RequireSize(Up,length(Gate),'MLP gate');
 aWeights.Activate(pointer(Gate),length(Gate),TPasLLMActivation.SwiGLU,0.0,nil,pointer(Up));

 result:=aWeights.LinearRows(aPrefix+'down_proj.weight',Gate,length(Gate) div aPositions);
 RequireSize(result,length(aInput),'MLP rows');

end;

// The token owns one command batch from the first input norm through the vocabulary projection.
// All reservations precede recording. In particular no larger scratch buffer replaces a recorded one.
function TPasLLMQwenHybridDecoder.TryDeviceToken(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                                                out aHidden,aLogits:TPasLLMFloatDynamicArray):boolean;
var Batch:TPasLLMQwenDecodeBatch;
    Vocabulary:TPasLLMPackedMatrix;
    Context:TPasLLMGPUContext;
    Normalized,Output:TPasLLMGPUBuffer;
    Embedding:TPasLLMFloatDynamicArray;
    Name:string;
    Index:TPasLLMInt32;
    Limit,Floats:TPasLLMInt64;
    Complete:boolean;
begin

 result:=false;
 if (not fWeights.GGUF) or (fExperts<>0) or (aPosition<>fLength) or Verifying or (length(fLayers)=0) then begin
  exit;
 end;
 Batch.Recording:=false;
 Batch.Tiles:=0;
 Batch.GPU:=fWeights.DeviceForLayer(fLayers[0].Prefix);
 if not assigned(Batch.GPU) then begin
  exit;
 end;
 Name:=OutputWeight;
 Vocabulary:=fWeights.CachedMatrix(Name);
 if (not assigned(Vocabulary)) or (Vocabulary.Width<>fWidth) or Vocabulary.PermutedHeads or
    (fWeights.DeviceForLayer(Name)<>Batch.GPU) then begin
  exit;
 end;
 Context:=Batch.GPU.GPUContext;
 Limit:=min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange) div SizeOf(TPasLLMFloat);
 Limit:=min(Limit,TPasLLMInt64(high(TPasLLMInt32)));
 Floats:=(2*TPasLLMInt64(fWidth))+(TPasLLMInt64(length(fLayers))*(fRotary+(2*fHeadWidth)));
 if (Floats>Limit) or ((TPasLLMInt64(Vocabulary.Rows)+fWidth)>Limit) then begin
  exit;
 end;

 // The upload holds the embedding, the final scale and a separate rotary table with head norms per layer.
 Embedding:=fWeights.Slice('model.language_model.embed_tokens.weight',TPasLLMInt64(aToken)*fWidth,fWidth);
 SetLength(Batch.Upload,Floats);
 Move(Embedding[0],Batch.Upload[0],fWidth*SizeOf(TPasLLMFloat));
 if length(fFinalNorm)=0 then begin
  fFinalNorm:=fWeights.Read('model.language_model.norm.weight');
 end;
 RequireSize(fFinalNorm,fWidth,'final norm');
 for Index:=0 to fWidth-1 do begin
  Batch.Upload[fWidth+Index]:=1.0+fFinalNorm[Index];
 end;
 Batch.Rotary:=RotaryTable(aRoPE);
 Context.Lock.Acquire;
 try
  for Index:=0 to length(fLayers)-1 do begin
   LoadNorms(fLayers[Index]);
   if not DevicePromptLayer(fLayers[Index],Embedding,Index,1,aRoPE[0],Complete,@Batch) then begin
    exit;
   end;
  end;
  Batch.State:=fWeights.Scratch(Context,10,fWidth,true);
  Normalized:=fWeights.Scratch(Context,4,fWidth,true);
  Batch.Input:=fWeights.UploadVector(Context,1,Batch.Upload,true);
  if (not assigned(Batch.State)) or (not assigned(Normalized)) or (not assigned(Batch.Input)) or
     (not fWeights.TryPrepareReadback(Context,Vocabulary.Rows+fWidth)) then begin
   exit;
  end;
  Output:=fWeights.VectorOutput;
  Batch.Partials:=fWeights.AttentionTiles(Context,fLength+1,fHeadWidth,fHeads);
  SetLength(aHidden,fWidth);
  SetLength(aLogits,Vocabulary.Rows);
  Batch.Recording:=true;
  Batch.GPU.BeginKernelBatch;
  try
   for Index:=0 to length(fLayers)-1 do begin
    if not DevicePromptLayer(fLayers[Index],Embedding,Index,1,aRoPE[0],Complete,@Batch) then begin
     raise EInvalidOpException.Create('Qwen layer lost its reserved decode workspace');
    end;
   end;
   Batch.GPU.RecordKernel(Context.GetKernel('rmsnorm',[],[]),[Batch.State,Batch.Input,Normalized],
                          ['count','rows','xCount1','xCount2','yCount1','yCount2','wOffset','epsilon'],
                          [fWidth,1,1,1,1,1,fWidth,PPasLLMUInt32(@fEpsilon)^],1);
   Vocabulary.RecordProjection(Batch.GPU,Vocabulary.ProjectionKernel(Context),Normalized,Output);
   Batch.GPU.RecordCopy(Normalized,Output,0,TPasLLMSizeInt(Vocabulary.Rows)*SizeOf(TPasLLMFloat),fWidth*SizeOf(TPasLLMFloat));
  except
   Batch.GPU.EndKernelBatch(false);
   raise;
  end;
  Batch.GPU.EndKernelBatch(true);
  Context.ReadBuffer(Output,0,pointer(aLogits),TPasLLMSizeInt(Vocabulary.Rows)*SizeOf(TPasLLMFloat));
  Context.ReadBuffer(Output,TPasLLMSizeInt(Vocabulary.Rows)*SizeOf(TPasLLMFloat),pointer(aHidden),fWidth*SizeOf(TPasLLMFloat));
  fWeights.CountResident(Batch.Tiles+length(Vocabulary.Tiles));
  inc(fLength);
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

procedure TPasLLMQwenHybridDecoder.Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                                       const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Layer:PPasLLMQwenLayerState;
    Normalized,Branch:TPasLLMFloatDynamicArray;
    Prefix:string;
begin

 if aPosition<>fLength then begin
  raise EArgumentException.Create('Qwen hybrid decoder position differs from its cached prefix');
 end;
 if length(aEmbedding)>0 then begin
  RequireSize(aEmbedding,fWidth,'external embedding');
  aHidden:=copy(aEmbedding);
 end else begin
  aHidden:=fWeights.Slice('model.language_model.embed_tokens.weight',TPasLLMInt64(aToken)*fWidth,fWidth);
 end;

 try
  for Index:=0 to length(fLayers)-1 do begin

   Layer:=@fLayers[Index];
   LoadNorms(Layer^);

   if assigned(fVisit) then begin
    fVisit(Index,aPosition,aHidden);
   end;
   Normalized:=Norm(aHidden,Layer^.InputNorm,fEpsilon,true);
   if Layer^.IsDelta then begin
    Branch:=PasLLMQwenDelta(fWeights,Layer^.Prefix+'linear_attn.',Normalized,fKeyHeads,fValueHeads,
                            fKeyWidth,fValueWidth,fKernel,fEpsilon,Layer^.Delta);
   end else begin
    Branch:=Attention(Layer^,Normalized,aPosition,aRoPE);
   end;
   Add(aHidden,Branch);

   Prefix:=Layer^.Prefix+'mlp.';
   Normalized:=Norm(aHidden,Layer^.PostNorm,fEpsilon,true);
   if fExperts>0 then begin
    Branch:=PasLLMQwenExperts(fWeights,Prefix,('blk.'+IntToStr(Index))+'.ffn_',Normalized,fExperts,fTop,true);
   end else begin
    Branch:=PasLLMQwenDenseMLP(fWeights,Prefix,Normalized);
   end;
   Add(aHidden,Branch);

  end;

  if length(fFinalNorm)=0 then begin
   fFinalNorm:=fWeights.Read('model.language_model.norm.weight');
  end;
  RequireSize(fFinalNorm,fWidth,'final norm');
  aHidden:=Norm(aHidden,fFinalNorm,fEpsilon,true);
  inc(fLength);

 except
  Reset;
  raise;
 end;

end;

// The feed-forward branch of all positions of a prompt block: dense layers project the rows together, routed experts
// are chosen position by position.
function TPasLLMQwenHybridDecoder.PromptFeedForward(const aIndex:TPasLLMInt32;const aInput:TPasLLMFloatDynamicArray;
                                                   const aPositions:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Prefix:string;
    Row:TPasLLMFloatDynamicArray;
    Position:TPasLLMInt32;
begin

 Prefix:=fLayers[aIndex].Prefix+'mlp.';
 if fExperts>0 then begin
  result:=nil;
  SetLength(result,length(aInput));
  for Position:=0 to aPositions-1 do begin
   Row:=PasLLMQwenExperts(fWeights,Prefix,('blk.'+IntToStr(aIndex))+'.ffn_',copy(aInput,Position*fWidth,fWidth),fExperts,fTop,true);
   Move(Row[0],result[Position*fWidth],fWidth*SizeOf(TPasLLMFloat));
  end;
  exit;
 end;

 result:=PasLLMQwenDenseMLP(fWeights,Prefix,aInput,aPositions);

end;

// Record a whole layer for the positions of a prompt block in one submission: the input norm, the Gated DeltaNet or
// attention operator with its residual and, in dense layers, the feed-forward branch with its residual. False leaves
// the hidden rows and every state as they were; aComplete tells whether the feed-forward branch ran as well.
function TPasLLMQwenHybridDecoder.DevicePromptLayer(var aLayer:TPasLLMQwenLayerState;var aHidden:TPasLLMFloatDynamicArray;
                                                   const aLayerIndex,aPositions,aRoPE:TPasLLMInt32;out aComplete:boolean;
                                                   const aBatch:PPasLLMQwenDecodeBatch):boolean;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Matrices:array[0..4] of TPasLLMPackedMatrix;
    Gate,Up,Down:TPasLLMPackedMatrix;
    Input,Norms,Normalized,Raw,Prepared,Core,Gated,Branch,Residual,GateValues,UpValues,Params,History,Memory,Keys,Values:TPasLLMGPUBuffer;
    ProjectedRow,Tables,Output:TPasLLMGPUBuffer;
    TableOffset:TPasLLMInt32;
    Upload,Table:TPasLLMFloatDynamicArray;
    Prefix:string;
    Width,KVWidth,Channels,ValueCount,RawWidth,PreparedWidth,CoreWidth,TableStride,Position,Axis,Index,Tiles:TPasLLMInt32;
    Largest,Limit:TPasLLMUInt64;
    Rope:TPasLLMLanguagePosition;
    Dense,CaptureDelta:boolean;

 function Match(const aMatrix:TPasLLMPackedMatrix;const aWidth,aRows:TPasLLMInt32;const aPermuted:boolean):boolean;
 begin
  result:=assigned(aMatrix) and (aMatrix.Width=aWidth) and (aMatrix.Rows=aRows) and (aMatrix.PermutedHeads=aPermuted);
 end;

 procedure Normalize(const aSource,aTarget:TPasLLMGPUBuffer;const aWeight:TPasLLMInt32);
 begin
  GPU.RecordKernel(Context.GetKernel('rmsnorm',[],[]),[aSource,Norms,aTarget],
                   ['count','rows','xCount1','xCount2','xStride1','yCount1','yCount2','yStride1','wOffset','epsilon'],
                   [fWidth,aPositions,aPositions,1,fWidth,aPositions,1,fWidth,aWeight*fWidth,PPasLLMUInt32(@fEpsilon)^],aPositions);
 end;

 procedure Accumulate(const aResidual,aBranch,aTarget:TPasLLMGPUBuffer);
 begin
  GPU.RecordKernel(Context.GetKernel('add',[],[]),[aResidual,aBranch,aTarget,aResidual],
                   ['count','rows','aCount1','aCount2','aStride1','bCount1','bCount2','bStride1','bRows',
                    'yCount1','yCount2','yStride1','factor'],
                   [fWidth,aPositions,aPositions,1,fWidth,aPositions,1,fWidth,aPositions,aPositions,1,fWidth,$3f800000],
                   (fWidth+255) div 256,aPositions);
 end;

 procedure AdvanceDelta(const aRaw,aCore:TPasLLMGPUBuffer;const aRows:TPasLLMInt32);
 begin
  GPU.RecordKernel(Context.GetKernel('qwenconv',[],[]),[aRaw,Params,History,Prepared],
                   ['keyWidth','valueWidth','keyHeads','valueHeads','taps','positions','inputStride','outputStride'],
                   [fKeyWidth,fValueWidth,fKeyHeads,fValueHeads,fKernel,aRows,RawWidth,PreparedWidth],(2*fKeyHeads)+fValueHeads);
  GPU.RecordKernel(Context.GetKernel('qwendelta',[],[]),[Prepared,Memory,aCore],
                   ['keyWidth','valueWidth','keyHeads','valueHeads','positions','inputStride','outputStride'],
                   [fKeyWidth,fValueWidth,fKeyHeads,fValueHeads,aRows,PreparedWidth,ValueCount],
                   (fValueWidth+15) div 16,fValueHeads);
 end;

 procedure RecordLayer;
 var RowIndex:TPasLLMInt32;
 begin

  // Independent positions share each projection. Only the convolution, the recurrence and the cache advance in order.
  Normalize(Input,Normalized,0);
  if aLayer.IsDelta then begin
   Matrices[0].RecordRows(GPU,Normalized,Raw,aPositions,0,RawWidth,false);
   Matrices[1].RecordRows(GPU,Normalized,Raw,aPositions,Channels,RawWidth,false);
   Matrices[2].RecordRows(GPU,Normalized,Raw,aPositions,Channels+ValueCount,RawWidth,false);
   Matrices[3].RecordRows(GPU,Normalized,Raw,aPositions,(Channels+ValueCount)+fValueHeads,RawWidth);

   // Keep the five packed projections batched. Only the recurrent kernels need a boundary at each saved prefix.
   if CaptureDelta then begin
    for RowIndex:=0 to aPositions-1 do begin
     GPU.RecordCopy(Raw,ProjectedRow,(TPasLLMSizeInt(RowIndex)*RawWidth)*SizeOf(TPasLLMFloat),0,RawWidth*SizeOf(TPasLLMFloat));
     AdvanceDelta(ProjectedRow,Gated,1);
     GPU.RecordCopy(Gated,Core,0,(TPasLLMSizeInt(RowIndex)*ValueCount)*SizeOf(TPasLLMFloat),ValueCount*SizeOf(TPasLLMFloat));
     if RowIndex<(aPositions-1) then begin
      CaptureVerifyStates(RowIndex,aLayerIndex,LayerStates(aLayerIndex),true);
     end;
    end;
   end else begin
    AdvanceDelta(Raw,Core,aPositions);
   end;

   GPU.RecordKernel(Context.GetKernel('qwendeltagate',[],[]),[Core,Raw,Params,Gated],
                    ['width','keyHeads','valueHeads','zOffset','normOffset','epsilon','sigmoidGate','coreStride',
                     'projectedStride','outputStride'],
                    [fValueWidth,fKeyHeads,fValueHeads,Channels,length(aLayer.Delta.Conv),PPasLLMUInt32(@fEpsilon)^,0,ValueCount,
                     RawWidth,ValueCount],fValueHeads,aPositions);
   Matrices[4].RecordRows(GPU,Gated,Branch,aPositions,0,fWidth);
  end else begin
   Matrices[0].RecordRows(GPU,Normalized,Raw,aPositions,0,RawWidth,false);
   Matrices[1].RecordRows(GPU,Normalized,Raw,aPositions,2*Width,RawWidth,false);
   Matrices[2].RecordRows(GPU,Normalized,Values,aPositions,fLength*KVWidth,KVWidth);
   GPU.RecordKernel(Context.GetKernel('qwenattentionprep',[],[]),[Raw,Tables,Prepared,Keys],
                    ['heads','width','rotary','tableOffset','keyOffset','epsilon','rawStride','tableStride','queryStride','keyStride'],
                    [fHeads,fHeadWidth,fRotary,TableOffset,fLength*KVWidth,PPasLLMUInt32(@fEpsilon)^,RawWidth,TableStride,
                     2*Width,KVWidth],fHeads+fKVHeads,aPositions);
   if assigned(aBatch) and assigned(aBatch^.Partials) then begin
    PasLLMRecordAttentionTiles(GPU,Prepared,Keys,Values,Core,aBatch^.Partials,fLength+1,fHeadWidth,fHeads,fKVHeads,0);
   end else begin
    GPU.RecordKernel(Context.GetKernel('attention',[],[]),[Prepared,Keys,Values,Core],
                     ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','causal','columns','qStride','kStride',
                      'vStride','yStride'],
                     [fHeadWidth,fHeads,fKVHeads,fLength,fLength+aPositions,1,aPositions,2*Width,KVWidth,KVWidth,Width],
                     fHeads,aPositions,(fHeadWidth+255) div 256);
   end;
   GPU.RecordKernel(Context.GetKernel('gated',['activation'],[8]),[Core,Prepared,Core],
                    ['rows','count','aCount1','aCount2','aStride1','bOffset','bCount1','bCount2','bStride1','yCount1','yCount2','yStride1'],
                    [aPositions,Width,aPositions,1,Width,Width,aPositions,1,2*Width,aPositions,1,Width],(Width+255) div 256,aPositions);
   Matrices[3].RecordRows(GPU,Core,Branch,aPositions,0,fWidth);
  end;

  // Add the operator to the residual rows, then the feed-forward branch of a dense layer.
  if Dense then begin
   Accumulate(Input,Branch,Residual);
   Normalize(Residual,Normalized,1);
   Gate.RecordRows(GPU,Normalized,GateValues,aPositions,0,Gate.Rows,false);
   Up.RecordRows(GPU,Normalized,UpValues,aPositions,0,Up.Rows);
   GPU.RecordKernel(Context.GetKernel('gated',[],[]),[GateValues,UpValues,GateValues],
                    ['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2'],
                    [1,Gate.Rows*aPositions,1,1,1,1,1,1],min(65535,1+(((Gate.Rows*aPositions)-1) div 256)));
   Down.RecordRows(GPU,GateValues,Branch,aPositions,0,fWidth);
   Accumulate(Residual,Branch,Output);
  end else begin
   Accumulate(Input,Branch,Output);
  end;

 end;

begin

 result:=false;
 aComplete:=false;
 GPU:=fWeights.DeviceForLayer(aLayer.Prefix);
 if (not assigned(GPU)) or (not fWeights.GGUF) then begin
  exit;
 end;

 // Resolve the resident matrices of the operator in the shapes its kernels expect.
 CaptureDelta:=Verifying and aLayer.IsDelta and (aPositions>1);
 TableOffset:=0;
 Width:=fHeads*fHeadWidth;
 KVWidth:=fKVHeads*fHeadWidth;
 ValueCount:=fValueHeads*fValueWidth;
 Channels:=((2*fKeyHeads)*fKeyWidth)+ValueCount;
 TableStride:=fRotary+(2*fHeadWidth);
 if aLayer.IsDelta then begin
  if (fKeyWidth>128) or (fValueWidth>128) then begin
   exit;
  end;
  Prefix:=aLayer.Prefix+'linear_attn.';
  Matrices[0]:=fWeights.CachedMatrix(Prefix+'in_proj_qkv.weight');
  Matrices[1]:=fWeights.CachedMatrix(Prefix+'in_proj_z.weight');
  Matrices[2]:=fWeights.CachedMatrix(Prefix+'in_proj_a.weight');
  Matrices[3]:=fWeights.CachedMatrix(Prefix+'in_proj_b.weight');
  Matrices[4]:=fWeights.CachedMatrix(Prefix+'out_proj.weight');
  if (not Match(Matrices[0],fWidth,Channels,fValueHeads<>fKeyHeads)) or
     (not Match(Matrices[1],fWidth,ValueCount,fValueHeads<>fKeyHeads)) or
     (not Match(Matrices[2],fWidth,fValueHeads,fValueHeads<>fKeyHeads)) or
     (not Match(Matrices[3],fWidth,fValueHeads,fValueHeads<>fKeyHeads)) or
     (not Match(Matrices[4],ValueCount,fWidth,fValueHeads<>fKeyHeads)) then begin
   exit;
  end;
  RawWidth:=(Channels+ValueCount)+(2*fValueHeads);
  PreparedWidth:=Channels+(2*fValueHeads);
  CoreWidth:=ValueCount;
 end else begin
  if (fHeadWidth>384) or ((TPasLLMUInt64(fLength+aPositions)*TPasLLMUInt32(KVWidth))>high(TPasLLMUInt32)) then begin
   exit;
  end;
  Prefix:=aLayer.Prefix+'self_attn.';
  Matrices[0]:=fWeights.CachedMatrix(Prefix+'q_proj.weight');
  Matrices[1]:=fWeights.CachedMatrix(Prefix+'k_proj.weight');
  Matrices[2]:=fWeights.CachedMatrix(Prefix+'v_proj.weight');
  Matrices[3]:=fWeights.CachedMatrix(Prefix+'o_proj.weight');
  Matrices[4]:=nil;
  if (not Match(Matrices[0],fWidth,2*Width,false)) or (not Match(Matrices[1],fWidth,KVWidth,false)) or
     (not Match(Matrices[2],fWidth,KVWidth,false)) or (not Match(Matrices[3],Width,fWidth,false)) then begin
   exit;
  end;
  RawWidth:=(2*Width)+KVWidth;
  PreparedWidth:=2*Width;
  CoreWidth:=Width;
 end;

 // Dense layers finish with their feed-forward branch, routed experts stay on the host.
 Gate:=nil;
 Up:=nil;
 Down:=nil;
 Dense:=false;
 if fExperts=0 then begin
  Gate:=fWeights.CachedMatrix(aLayer.Prefix+'mlp.gate_proj.weight');
  Up:=fWeights.CachedMatrix(aLayer.Prefix+'mlp.up_proj.weight');
  Down:=fWeights.CachedMatrix(aLayer.Prefix+'mlp.down_proj.weight');
  Dense:=assigned(Gate) and Match(Gate,fWidth,Gate.Rows,false) and Match(Up,fWidth,Gate.Rows,false) and
         Match(Down,Gate.Rows,fWidth,false);
 end;

 // Every workspace row and the uploaded rows with their rotary tables stay within one storage buffer.
 if assigned(aBatch) and ((not Dense) or (GPU<>aBatch^.GPU)) then begin
  exit;
 end;
 Context:=GPU.GPUContext;
 Largest:=max(max(RawWidth,PreparedWidth),max(CoreWidth,fWidth+TableStride));
 if Dense then begin
  Largest:=max(Largest,TPasLLMUInt64(Gate.Rows));
 end;
 Limit:=min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange) div SizeOf(TPasLLMFloat);
 Limit:=min(Limit,TPasLLMUInt64(high(TPasLLMInt32)));
 if (Largest*TPasLLMUInt64(aPositions))>Limit then begin
  exit;
 end;
 if aLayer.IsDelta then begin
  PrepareDelta(fWeights,Prefix,fKeyHeads,fValueHeads,fKeyWidth,fValueWidth,fKernel,aLayer.Delta);
 end;

 if not assigned(aBatch) then begin
  Context.Lock.Acquire;
 end;
 try

  // Reserve the whole workspace before any state becomes device-owned.
  if not assigned(aLayer.BlockNorms) then begin
   SetLength(aLayer.BlockNorms,2*fWidth);
   for Index:=0 to fWidth-1 do begin
    aLayer.BlockNorms[Index]:=1.0+aLayer.InputNorm[Index];
    aLayer.BlockNorms[fWidth+Index]:=1.0+aLayer.PostNorm[Index];
   end;
  end;
  Norms:=fWeights.StateBuffer(Context,aLayer.BlockNorms,false);
  Raw:=fWeights.Scratch(Context,0,RawWidth*aPositions,true);
  ProjectedRow:=nil;
  if CaptureDelta then begin
   ProjectedRow:=fWeights.Scratch(Context,9,RawWidth,true);
   if not assigned(ProjectedRow) then begin
    exit;
   end;
   Prepared:=fWeights.Scratch(Context,1,PreparedWidth,true);
  end else begin
   Prepared:=fWeights.Scratch(Context,1,PreparedWidth*aPositions,true);
  end;
  Core:=fWeights.Scratch(Context,2,CoreWidth*aPositions,true);
  Gated:=fWeights.Scratch(Context,3,ValueCount*aPositions,true);
  Normalized:=fWeights.Scratch(Context,4,fWidth*aPositions,true);
  Branch:=fWeights.Scratch(Context,5,fWidth*aPositions,true);
  Residual:=fWeights.Scratch(Context,6,fWidth*aPositions,true);
  GateValues:=nil;
  UpValues:=nil;
  if Dense then begin
   GateValues:=fWeights.Scratch(Context,7,Gate.Rows*aPositions,true);
   UpValues:=fWeights.Scratch(Context,8,Up.Rows*aPositions,true);
  end;
  if (not assigned(Norms)) or (not assigned(Raw)) or (not assigned(Prepared)) or (not assigned(Core)) or
     (not assigned(Gated)) or (not assigned(Normalized)) or (not assigned(Branch)) or (not assigned(Residual)) or
     (Dense and ((not assigned(GateValues)) or (not assigned(UpValues)))) or
     (not fWeights.TryPrepareReadback(Context,fWidth*aPositions)) then begin
   exit;
  end;

  // The recurrent states, or the key and value rows with one rotary table and both head norms per position.
  Params:=nil;
  Memory:=nil;
  History:=nil;
  Keys:=nil;
  Values:=nil;
  if aLayer.IsDelta then begin
   PrepareDeviceParameters(aLayer.Delta,fValueWidth,fValueHeads);
   Params:=fWeights.StateBuffer(Context,aLayer.Delta.DeviceParameters,false);
   if assigned(Params) then begin
    Memory:=fWeights.StateBuffer(Context,aLayer.Delta.Memory);
   end;
   if assigned(Memory) then begin
    History:=fWeights.StateBuffer(Context,aLayer.Delta.History);
   end;
   if not assigned(History) then begin
    exit;
   end;
   Upload:=aHidden;
  end else begin
   ReserveKV(aLayer,fLength+aPositions);
   Keys:=fWeights.StateBuffer(Context,aLayer.Keys);
   Values:=fWeights.StateBuffer(Context,aLayer.Values);
   if (not assigned(Keys)) or (not assigned(Values)) then begin
    exit;
   end;
   if assigned(aBatch) then begin
    TableOffset:=(2*fWidth)+(aLayerIndex*TableStride);
    if not aBatch^.Recording then begin
     if fRotary>0 then begin
      Move(aBatch^.Rotary[0],aBatch^.Upload[TableOffset],fRotary*SizeOf(TPasLLMFloat));
     end;
     Move(aLayer.QueryNorm[0],aBatch^.Upload[TableOffset+fRotary],fHeadWidth*SizeOf(TPasLLMFloat));
     Move(aLayer.KeyNorm[0],aBatch^.Upload[(TableOffset+fRotary)+fHeadWidth],fHeadWidth*SizeOf(TPasLLMFloat));
    end;
   end else begin
    TableOffset:=aPositions*fWidth;
    Upload:=nil;
    SetLength(Upload,TPasLLMSizeInt(aPositions)*(fWidth+TableStride));
    Move(aHidden[0],Upload[0],length(aHidden)*SizeOf(TPasLLMFloat));
    for Position:=0 to aPositions-1 do begin
     for Axis:=0 to length(Rope)-1 do begin
      Rope[Axis]:=aRoPE+Position;
     end;
     Table:=RotaryTable(Rope);
     Index:=TableOffset+(Position*TableStride);
     if fRotary>0 then begin
      Move(Table[0],Upload[Index],fRotary*SizeOf(TPasLLMFloat));
     end;
     Move(aLayer.QueryNorm[0],Upload[Index+fRotary],fHeadWidth*SizeOf(TPasLLMFloat));
     Move(aLayer.KeyNorm[0],Upload[(Index+fRotary)+fHeadWidth],fHeadWidth*SizeOf(TPasLLMFloat));
    end;
   end;
  end;
  if assigned(aBatch) then begin
   // The reservation pass leaves every history, KV row and residual untouched.
   if not aBatch^.Recording then begin
    aComplete:=true;
    result:=true;
    exit;
   end;
   Tables:=aBatch^.Input;
   if aLayerIndex=0 then begin
    Input:=Tables;
   end else begin
    Input:=aBatch^.State;
   end;
   Output:=aBatch^.State;
   RecordLayer;
  end else begin
   Input:=fWeights.UploadVector(Context,1,Upload,true);
   if not assigned(Input) then begin
    exit;
   end;
   Tables:=Input;
   Output:=fWeights.VectorOutput;

   GPU.BeginKernelBatch;
   try
    RecordLayer;
   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);
   Context.ReadBuffer(Output,0,pointer(aHidden),length(aHidden)*SizeOf(TPasLLMFloat));
  end;
  Tiles:=0;
  for Index:=0 to length(Matrices)-1 do begin
   if assigned(Matrices[Index]) then begin
    inc(Tiles,length(Matrices[Index].Tiles));
   end;
  end;
  if Dense then begin
   inc(Tiles,(length(Gate.Tiles)+length(Up.Tiles))+length(Down.Tiles));
  end;
  if assigned(aBatch) then begin
   inc(aBatch^.Tiles,Tiles);
  end else begin
   fWeights.CountResident(Tiles);
  end;
  aComplete:=Dense;
  result:=true;

 finally
  if not assigned(aBatch) then begin
   Context.Lock.Release;
  end;
 end;

end;

procedure TPasLLMQwenHybridDecoder.StepBlock(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                            out aRows:TPasLLMFloatDynamicArrayDynamicArray);
var First,Positions,Position,Index,Vocabulary:TPasLLMInt32;
    Layer:PPasLLMQwenLayerState;
    Hidden,Normalized,Branch,Row:TPasLLMFloatDynamicArray;
    Complete:boolean;
    AfterDeltaRow:TPasLLMQwenDeltaRowEvent;

 // On the device a layer runs as a whole only with resident matrices, the first scalar visit puts them there.
 function Ready:boolean;
 const DeltaSuffixes:array[0..4] of string=('linear_attn.in_proj_qkv.weight','linear_attn.in_proj_z.weight',
                                           'linear_attn.in_proj_a.weight','linear_attn.in_proj_b.weight',
                                           'linear_attn.out_proj.weight');
       AttentionSuffixes:array[0..3] of string=('self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight',
                                               'self_attn.o_proj.weight');
       DenseSuffixes:array[0..2] of string=('mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight');
 var LayerIndex,Suffix:TPasLLMInt32;
     Current:PPasLLMQwenLayerState;
 begin
  result:=true;
  if fWeights.GGUF then begin
   for LayerIndex:=0 to length(fLayers)-1 do begin
    Current:=@fLayers[LayerIndex];
    if assigned(fWeights.DeviceForLayer(Current^.Prefix)) then begin
     if Current^.IsDelta then begin
      for Suffix:=0 to length(DeltaSuffixes)-1 do begin
       if not assigned(fWeights.CachedMatrix(Current^.Prefix+DeltaSuffixes[Suffix])) then begin
        result:=false;
        exit;
       end;
      end;
     end else begin
      for Suffix:=0 to length(AttentionSuffixes)-1 do begin
       if not assigned(fWeights.CachedMatrix(Current^.Prefix+AttentionSuffixes[Suffix])) then begin
        result:=false;
        exit;
       end;
      end;
     end;
     if fExperts=0 then begin
      for Suffix:=0 to length(DenseSuffixes)-1 do begin
       if not assigned(fWeights.CachedMatrix(Current^.Prefix+DenseSuffixes[Suffix])) then begin
        result:=false;
        exit;
       end;
      end;
     end;
    end;
   end;
  end;
 end;

 procedure SingleStep;
 var Rope:TPasLLMLanguagePosition;
     Axis:TPasLLMInt32;
 begin
  for Axis:=0 to length(Rope)-1 do begin
   Rope[Axis]:=aRoPE+First;
  end;
  Step(aTokens[First],aPosition+First,Rope,nil,aRows[First]);
  inc(First);
 end;

begin

 // Check the whole block before the first state changes.
 Positions:=length(aTokens);
 if (aPosition<>fLength) or (Positions<1) or (Positions>32) or (aPosition>(high(TPasLLMInt32)-Positions)) or
    (aRoPE>(high(TPasLLMInt32)-(Positions-1))) then begin
  raise EArgumentException.Create('Invalid Qwen hybrid prompt block');
 end;
 Vocabulary:=TPasJSON.GetInt64(fConfig.Properties['vocab_size'],0);
 for Position:=0 to Positions-1 do begin
  if (aTokens[Position]<0) or ((Vocabulary>0) and (aTokens[Position]>=Vocabulary)) then begin
   raise EArgumentException.Create('Invalid Qwen hybrid prompt token');
  end;
 end;

 SetLength(aRows,Positions);
 First:=0;
 AfterDeltaRow:=nil;
 if Verifying then begin
  AfterDeltaRow:=CaptureDeltaRow;
 end;
 try

  // Streaming device placements keep their bounded single steps.
  if (not Verifying) and (not Ready) then begin
   SingleStep;
   if (First<Positions) and (not Ready) then begin
    while First<Positions do begin
     SingleStep;
    end;
   end;
  end;
  dec(Positions,First);
  if (not Verifying) and (Positions<=1) then begin
   if Positions=1 then begin
    SingleStep;
   end;
   exit;
  end;

  // Every position keeps its own residual row through all layers.
  SetLength(Hidden,TPasLLMSizeInt(Positions)*fWidth);
  for Position:=0 to Positions-1 do begin
   Row:=fWeights.Slice('model.language_model.embed_tokens.weight',TPasLLMInt64(aTokens[First+Position])*fWidth,fWidth);
   RequireSize(Row,fWidth,'input embedding');
   Move(Row[0],Hidden[Position*fWidth],fWidth*SizeOf(TPasLLMFloat));
  end;

  for Index:=0 to length(fLayers)-1 do begin

   Layer:=@fLayers[Index];
   LoadNorms(Layer^);
   if assigned(fVisit) then begin
    fVisit(Index,aPosition+First,Hidden);
   end;
   if not DevicePromptLayer(Layer^,Hidden,Index,Positions,aRoPE+First,Complete) then begin
    Normalized:=Norm(Hidden,Layer^.InputNorm,fEpsilon,true);
    if Layer^.IsDelta then begin
     Branch:=PasLLMQwenDeltaRows(fWeights,Layer^.Prefix+'linear_attn.',Normalized,fWidth,fKeyHeads,fValueHeads,
                                 fKeyWidth,fValueWidth,fKernel,fEpsilon,Layer^.Delta,false,Index,AfterDeltaRow);
    end else begin
     Branch:=PromptAttention(Layer^,Normalized,Positions,aRoPE+First);
    end;
    Add(Hidden,Branch);
   end;

   if not Complete then begin
    Normalized:=Norm(Hidden,Layer^.PostNorm,fEpsilon,true);
    Add(Hidden,PromptFeedForward(Index,Normalized,Positions));
   end;

  end;

  if length(fFinalNorm)=0 then begin
   fFinalNorm:=fWeights.Read('model.language_model.norm.weight');
  end;
  RequireSize(fFinalNorm,fWidth,'final norm');
  if Verifying then begin
   for Position:=0 to Positions-1 do begin
    CaptureVerifyHidden(Position,copy(Hidden,Position*fWidth,fWidth));
   end;
  end;
  Hidden:=Norm(Hidden,fFinalNorm,fEpsilon,true);
  for Position:=0 to Positions-1 do begin
   aRows[First+Position]:=copy(Hidden,Position*fWidth,fWidth);
  end;
  inc(fLength,Positions);

 except
  Reset;
  raise;
 end;

end;

procedure TPasLLMQwenHybridDecoder.VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                             out aRows:TPasLLMFloatDynamicArrayDynamicArray);
begin
 StepBlock(aTokens,aPosition,aRoPE,aRows);
end;

function TPasLLMQwenHybridDecoder.EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
begin
 result:=PasLLMQwenImage(fWeights,fRootConfig.Properties['vision_config'] as TPasJSONItemObject,aImage,
                         fRootConfig.Properties['processor_config'] as TPasJSONItemObject);
end;

{ TPasLLMQwenHybridMTPHead }

constructor TPasLLMQwenHybridMTPHead.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
begin

 inherited Create(aWeights,aConfig);
 if not Available(aWeights,aConfig) then begin
  raise EArgumentException.Create('Missing Qwen MTP head');
 end;

 // The prediction layer shares the decoder kernels and geometry, with its own keys and values.
 fDecoder:=TPasLLMQwenHybridDecoder.Create(aWeights,aConfig);
 fLayer.Prefix:='mtp.layers.0.';
 fExpertPrefix:=('blk.'+IntToStr(length(fDecoder.fLayers)))+'.ffn_';
 fDecoder.LoadNorms(fLayer);
 fEmbeddingNorm:=aWeights.Read('mtp.pre_fc_norm_embedding.weight');
 fHiddenNorm:=aWeights.Read('mtp.pre_fc_norm_hidden.weight');
 if aWeights.Has('mtp.norm.weight') then begin
  fOutputNorm:=aWeights.Read('mtp.norm.weight');
 end else begin
  fOutputNorm:=aWeights.Read('model.language_model.norm.weight');
 end;
 RequireSize(fEmbeddingNorm,fDecoder.fWidth,'MTP embedding norm');
 RequireSize(fHiddenNorm,fDecoder.fWidth,'MTP hidden norm');
 RequireSize(fOutputNorm,fDecoder.fWidth,'MTP output norm');

 // Tied checkpoints project onto the target embedding table even when the head has its own input embeddings.
 fEmbeddingName:='model.language_model.embed_tokens.weight';
 if aWeights.Has('mtp.embed_tokens.weight') then begin
  fEmbeddingName:='mtp.embed_tokens.weight';
 end;
 fOutputName:=fDecoder.OutputWeight;
 if aWeights.Has('mtp.lm_head.weight') then begin
  fOutputName:='mtp.lm_head.weight';
 end;

end;

destructor TPasLLMQwenHybridMTPHead.Destroy;
begin
 DoTruncate(0);
 FreeAndNil(fDecoder);
 inherited Destroy;
end;

class function TPasLLMQwenHybridMTPHead.Available(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject):boolean;
var Config:TPasJSONItemObject;
    Architecture:TPasLLMUTF8String;
begin

 result:=false;
 if (not assigned(aWeights)) or (not assigned(aConfig)) then begin
  exit;
 end;
 Architecture:=TPasJSON.GetString(aConfig.Properties['model_type']);
 if (Architecture<>'qwen3_5') and (Architecture<>'qwen3_5_moe') then begin
  exit;
 end;
 Config:=aConfig.Properties['text_config'] as TPasJSONItemObject;
 if not assigned(Config) then begin
  Config:=aConfig;
 end;

 result:=(TPasJSON.GetInt64(Config.Properties['mtp_num_hidden_layers'],1)=1) and aWeights.Has('mtp.fc.weight');

end;

procedure TPasLLMQwenHybridMTPHead.DoStep(const aToken,aPosition:TPasLLMInt32;const aPrevious:TPasLLMFloatDynamicArray;
                                          const aNeedLogits:boolean;out aHidden,aLogits:TPasLLMFloatDynamicArray);
var Width,Axis:TPasLLMInt32;
    Rope:TPasLLMLanguagePosition;
    Embedding,Previous,Joined,Branch:TPasLLMFloatDynamicArray;
    Prefix:string;
begin

 // Project the separately normalized next token and preceding output into one hidden row.
 Width:=fDecoder.fWidth;
 RequireSize(aPrevious,Width,'MTP preceding hidden state');
 Embedding:=Norm(fWeights.Slice(fEmbeddingName,TPasLLMInt64(aToken)*Width,Width),fEmbeddingNorm,fDecoder.fEpsilon,true);
 Previous:=Norm(aPrevious,fHiddenNorm,fDecoder.fEpsilon,true);
 SetLength(Joined,Width*2);
 Move(Embedding[0],Joined[0],Width*SizeOf(TPasLLMFloat));
 Move(Previous[0],Joined[Width],Width*SizeOf(TPasLLMFloat));
 aHidden:=fWeights.Linear('mtp.fc.weight',Joined);
 RequireSize(aHidden,Width,'MTP input projection');

 // The cache counts pairs already processed. Rotary positions follow their target tokens.
 for Axis:=0 to length(Rope)-1 do begin
  Rope[Axis]:=aPosition;
 end;
 Branch:=fDecoder.Attention(fLayer,Norm(aHidden,fLayer.InputNorm,fDecoder.fEpsilon,true),Count,Rope);
 Add(aHidden,Branch);
 Branch:=Norm(aHidden,fLayer.PostNorm,fDecoder.fEpsilon,true);
 Prefix:=fLayer.Prefix+'mlp.';
 if fDecoder.fExperts>0 then begin
  Branch:=PasLLMQwenExperts(fWeights,Prefix,fExpertPrefix,Branch,fDecoder.fExperts,fDecoder.fTop,true);
 end else begin
  Branch:=PasLLMQwenDenseMLP(fWeights,Prefix,Branch);
 end;
 Add(aHidden,Branch);

 // The normalized prediction feeds both the next prediction layer and the vocabulary projection.
 aHidden:=Norm(aHidden,fOutputNorm,fDecoder.fEpsilon,true);
 aLogits:=nil;
 if aNeedLogits then begin
  aLogits:=fWeights.Linear(fOutputName,aHidden);
 end;

end;

// The target already supplied every hidden row. Only the keys and values of the confirmed pairs survive a restart.
function TPasLLMQwenHybridMTPHead.TryPrime(const aTokens,aRope:TPasLLMInt32DynamicArray;
                                           const aPrevious:TPasLLMFloatDynamicArrayDynamicArray):boolean;
const BatchSize=64;
var First,Rows,Row,Axis,Width,KVWidth:TPasLLMInt32;
    Position:TPasLLMLanguagePosition;
    Embedding,Previous,Joined,Input,Keys,Values,Key:TPasLLMFloatDynamicArray;
    Prefix:string;
begin

 if (Count<>0) or (length(aTokens)=0) then begin
  result:=false;
  exit;
 end;
 if {$if sizeof(pointer)>4}(length(aTokens)>high(TPasLLMInt32)) or {$ifend}
    (length(aTokens)<>length(aRope)) or (length(aTokens)<>length(aPrevious)) then begin
  raise ERangeError.Create('Invalid confirmed MTP block');
 end;

 Width:=fDecoder.fWidth;
 KVWidth:=fDecoder.fKVHeads*fDecoder.fHeadWidth;
 Prefix:=fLayer.Prefix+'self_attn.';
 try
  fDecoder.ReserveKV(fLayer,length(aTokens));
  First:=0;
  while First<length(aTokens) do begin
   Rows:=min(BatchSize,length(aTokens)-First);
   SetLength(Joined,TPasLLMSizeInt(Rows)*Width*2);

   // Each input is the next token embedding followed by the preceding target state.
   for Row:=0 to Rows-1 do begin
    if (aTokens[First+Row]<0) or (aRope[First+Row]<0) then begin
     raise ERangeError.Create('Invalid confirmed MTP position');
    end;
    RequireSize(aPrevious[First+Row],Width,'confirmed target state');
    Embedding:=Norm(fWeights.Slice(fEmbeddingName,TPasLLMInt64(aTokens[First+Row])*Width,Width),fEmbeddingNorm,fDecoder.fEpsilon,true);
    Previous:=Norm(aPrevious[First+Row],fHiddenNorm,fDecoder.fEpsilon,true);
    Move(Embedding[0],Joined[TPasLLMSizeInt(Row)*2*Width],Width*SizeOf(TPasLLMFloat));
    Move(Previous[0],Joined[((TPasLLMSizeInt(Row)*2)+1)*Width],Width*SizeOf(TPasLLMFloat));
   end;

   Input:=Norm(fWeights.VerifyLinearRows('mtp.fc.weight',Joined,2*Width),fLayer.InputNorm,fDecoder.fEpsilon,true);
   RequireSize(Input,Rows*Width,'confirmed MTP input projection');
   Keys:=Norm(fWeights.VerifyLinearRows(Prefix+'k_proj.weight',Input,Width),fLayer.KeyNorm,fDecoder.fEpsilon,true);
   Values:=fWeights.VerifyLinearRows(Prefix+'v_proj.weight',Input,Width);
   RequireSize(Keys,Rows*KVWidth,'confirmed MTP keys');
   RequireSize(Values,Rows*KVWidth,'confirmed MTP values');

   // The next attention dispatch uploads this host cache, with the original absolute rotary positions.
   for Row:=0 to Rows-1 do begin
    for Axis:=0 to high(Position) do begin
     Position[Axis]:=aRope[First+Row];
    end;
    Key:=copy(Keys,Row*KVWidth,KVWidth);
    fDecoder.RotateHeads(Key,fDecoder.fKVHeads,fDecoder.RotaryTable(Position));
    Move(Key[0],fLayer.Keys[TPasLLMSizeInt(First+Row)*KVWidth],KVWidth*SizeOf(TPasLLMFloat));
   end;
   Move(Values[0],fLayer.Values[TPasLLMSizeInt(First)*KVWidth],length(Values)*SizeOf(TPasLLMFloat));
   inc(First,Rows);
  end;
  fCount:=length(aTokens);
 except
  DoTruncate(0);
  raise;
 end;
 result:=true;

end;

// Each appended row overwrites its cache slot. Only a full reset releases the backing buffers.
procedure TPasLLMQwenHybridMTPHead.DoTruncate(const aCount:TPasLLMInt32);
begin
 if (aCount=0) and assigned(fLayer.Keys) then begin
  fWeights.ReleaseState(fLayer.Keys);
  fWeights.ReleaseState(fLayer.Values);
  fLayer.Keys:=nil;
  fLayer.Values:=nil;
 end;
end;

end.
