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
unit PasLLM.Arch.Inkling;

{$i PasLLM.inc}

interface

uses SysUtils,PasJSON,PasLLM.Types,PasLLM.Arch.Language;

type TPasLLMInklingCache=record
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
      History:array[0..3] of TPasLLMFloatDynamicArray;
      DeviceAttention:boolean;
      DevicePost:array[2..3] of boolean;
     end;
     PPasLLMInklingCache=^TPasLLMInklingCache;
     TPasLLMInklingCaches=array of TPasLLMInklingCache;
     TPasLLMInklingAxes=array[0..2] of TPasLLMFloatDynamicArray;
     TPasLLMInklingHeadWeights=array[0..3] of TPasLLMFloatDynamicArray;
     PPasLLMInklingHeadWeights=^TPasLLMInklingHeadWeights;
     TPasLLMInklingLayerHeadWeights=array of TPasLLMInklingHeadWeights;
     TPasLLMInklingVisit=record
      Inputs:TPasLLMInklingAxes;
      Messages:TPasLLMFloatDynamicArrayDynamicArray;
      Projected:array[0..7] of TPasLLMFloatDynamicArray;
      Position:TPasLLMInt32;
      Cache:PPasLLMInklingCache;
      Filtered:array[2..3] of boolean;
      Blocks:TPasLLMFloatDynamicArrayDynamicArray;
      Skip:TPasLLMFloatDynamicArray;
      Message:TPasLLMFloatDynamicArray;
      Normal:TPasLLMFloatDynamicArray;
      Scores:TPasLLMFloatDynamicArray;
      ExpertOutput:TPasLLMFloatDynamicArray;
     end;
     PPasLLMInklingVisit=^TPasLLMInklingVisit;
     TPasLLMInklingVisits=array of TPasLLMInklingVisit;

     { TPasLLMInklingDecoder }
     TPasLLMInklingDecoder=class(TPasLLMLanguageDecoder)
      private
       fWidth:TPasLLMInt32;
       fLayers:TPasLLMInt32;
       fPasses:TPasLLMInt32;
       fStart:TPasLLMInt32;
       fStop:TPasLLMInt32;
       fBlock:TPasLLMInt32;
       fTaps:TPasLLMInt32;
       fWindow:TPasLLMInt32;
       fLocal:TPasLLMUInt8DynamicArray;
       fCache:TPasLLMInklingCaches;
       fProfiles:TPasLLMFloatDynamicArrayDynamicArray;
       fHeadWeights:TPasLLMInklingLayerHeadWeights;
       fPostWeights:array[2..3] of TPasLLMFloatDynamicArrayDynamicArray;
       fInputNorms:array of TPasLLMInklingAxes;
       fMLPNorms:TPasLLMFloatDynamicArrayDynamicArray;
       fExpertScales:TPasLLMFloatDynamicArrayDynamicArray;
       fAttentionQueries:TPasLLMFloatDynamicArrayDynamicArray;
       fLoopQueries:TPasLLMFloatDynamicArrayDynamicArray;
       fMLPQueries:TPasLLMFloatDynamicArrayDynamicArray;
       fEpsilon:TPasLLMFloat;
       fNext:TPasLLMInt32;
       function Name(const aHF,aGG:string):string;
       procedure ReleaseCaches;
       function SlidingCache(const aSlot:TPasLLMInt32):boolean;
       function AttentionCapacity(const aLayer,aPosition,aWidth:TPasLLMInt32;const aCache:PPasLLMInklingCache):TPasLLMInt32;
       procedure ResizeHostCache(const aCount:TPasLLMSizeInt;const aCache:PPasLLMInklingCache);
       function AttentionNorm(const aLayer,aAxis:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function AttentionWeight(const aLayer,aProjection:TPasLLMInt32):string;
       procedure ProjectAttentionRows(const aLayer:TPasLLMInt32;var aVisits:TPasLLMInklingVisits);
       procedure ProjectAttention(const aLayer,aPosition:TPasLLMInt32;const aCache:PPasLLMInklingCache;var aInputs:TPasLLMInklingAxes;
                                  const aMessages:TPasLLMFloatDynamicArrayDynamicArray;var aVisit:TPasLLMInklingVisit;
                                  out aQuery,aKey,aValue,aRelative,aGate,aSinks,aKeyTaps,aValueTaps,aAttended:TPasLLMFloatDynamicArray);
       function Attention(const aLayer,aPosition:TPasLLMInt32;const aCache:PPasLLMInklingCache;
                          var aInputs:TPasLLMInklingAxes;const aMessages:TPasLLMFloatDynamicArrayDynamicArray;
                          var aVisit:TPasLLMInklingVisit):TPasLLMFloatDynamicArray;
       function Convolve(const aLayer,aPosition,aSlot,aHeads:TPasLLMInt32;const aCache:PPasLLMInklingCache;
                         const aInput,aDynamic:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function DecodeExpertTile(const aName:string;const aFirst,aCount:Int64):TPasLLMFloatDynamicArray;
       function Expert(const aLayer,aExpert:TPasLLMInt32;const aGate:boolean;const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function TryRoutedExperts(const aLayer:TPasLLMInt32;const aExperts:TPasLLMInt32DynamicArray;
                                 const aInput,aChosen:TPasLLMFloatDynamicArray;const aFactor:TPasLLMDouble;
                                 const aGateCap,aUpCap:TPasLLMFloat;var aVisit:TPasLLMInklingVisit;out aOutput:TPasLLMFloatDynamicArray):boolean;
       function TryProjectControlledRouter(const aLayer:TPasLLMInt32;const aRouter:string;
                                           const aInput,aMessage:TPasLLMFloatDynamicArray;
                                           out aNormal,aScores:TPasLLMFloatDynamicArray):boolean;
       function MoE(const aLayer:TPasLLMInt32;const aInput,aMessage:TPasLLMFloatDynamicArray;var aVisit:TPasLLMInklingVisit):TPasLLMFloatDynamicArray;
       function ControlWeight(const aLayer,aSlot:TPasLLMInt32;const aPart:string):string;
       function TryDeviceControls(const aLayer,aSlot:TPasLLMInt32;const aInputs,aMessages:array of TPasLLMFloatDynamicArray;
                                  var aOutputs:array of TPasLLMFloatDynamicArray):boolean;
       function Control(const aLayer,aSlot:TPasLLMInt32;const aInput,aMessage:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function LoopQueries(const aLayer:TPasLLMInt32):TPasLLMFloatDynamicArray;
       procedure PrepareLayer(const aLayer:TPasLLMInt32;const aInput:TPasLLMFloatDynamicArray;
                              var aBlocks:TPasLLMFloatDynamicArrayDynamicArray;var aVisit:TPasLLMInklingVisit);
       function Layer(const aLayer,aCache,aPosition:TPasLLMInt32;var aVisit:TPasLLMInklingVisit):TPasLLMFloatDynamicArray;
      protected
       function OutputWeight:string; override;
       function OutputSoftCap:TPasLLMFloat; override;
       function OutputVocabulary(const aProjected:TPasLLMInt32):TPasLLMInt32; override;
       function LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates; override;
       procedure VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                            out aRows:TPasLLMFloatDynamicArrayDynamicArray); override;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       procedure Reset; override;
       function CachedPositions:TPasLLMInt32; override;
       function MutableStates:TPasLLMLanguageStates; override;
       procedure Truncate(const aPosition:TPasLLMInt32); override;
       procedure StepBlock(const aTokens:array of TPasLLMInt32;const aPosition:TPasLLMInt32;
                           out aRows:TPasLLMFloatDynamicArrayDynamicArray;const aEmbedding:TPasLLMFloatDynamicArray=nil);
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray); override;
       function Logits(const aHidden:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray; override;
       function EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens; override;
     end;

implementation

uses Math,PasMP,PasLLM.Arch.Inkling.Vision,PasLLM.SafeTensors,PasLLM.Backend.GPU,PasLLM.Backend.CPU;

const HF='model.llm.';
      E2M1:array[0..7] of TPasLLMFloat=(0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0);
      HFCtrl:array[0..3] of string=('attn','k','v','mlp');
      GGCtrl:array[0..3] of string=('q','k','v','ffn');
      AttentionAxes:array[0..7] of TPasLLMInt32=(0,1,2,0,0,0,1,2);

type TPasLLMInklingControlBatch=record
      Down:array[0..2] of TPasLLMGPUBuffer;
      Forget:array[0..2] of TPasLLMGPUBuffer;
      Gain:array[0..2] of TPasLLMGPUBuffer;
      Source:array[0..2] of TPasLLMGPUBuffer;
      Rank:array[0..2] of TPasLLMInt32;
      Count:TPasLLMInt32;
      Width:TPasLLMInt32;
      MaxRank:TPasLLMInt32;
      Epsilon:TPasLLMFloat;
      Normal:TPasLLMGPUBuffer;
      Low:TPasLLMGPUBuffer;
      Gates:TPasLLMGPUBuffer;
      Normalize:TPasLLMGPUKernel;
      Project:TPasLLMGPUKernel;
      MixGates:TPasLLMGPUKernel;
      function Resolve(const aDecoder:TPasLLMInklingDecoder;const aLayer,aFirst,aCount:TPasLLMInt32):boolean;
      function Workspace(const aWeights:TPasLLMLanguageWeights;const aContext:TPasLLMGPUContext;const aBase:TPasLLMInt32;
                         const aOptional:boolean):boolean;
      procedure Upload(const aWeights:TPasLLMLanguageWeights;const aContext:TPasLLMGPUContext;
                       const aInputs,aMessages:array of TPasLLMFloatDynamicArray;const aOutput:TPasLLMFloatDynamicArray);
      procedure RecordControls(const aGPU:TPasLLMBackendGPU;const aTarget:TPasLLMGPUBuffer);
     end;

     TPasLLMInklingRouterBatch=record
      Controls:TPasLLMInklingControlBatch;
      Controlled:boolean;
      Matrix:TPasLLMPackedMatrix;
      Dense:TPasLLMGPUBuffer;
      Scales:TPasLLMGPUBuffer;
      Normalize:TPasLLMGPUKernel;
      Project:TPasLLMGPUKernel;
      Width:TPasLLMInt32;
      Rows:TPasLLMInt32;
      Tiles:TPasLLMInt32;
      Epsilon:TPasLLMFloat;
      Bank:TPasLLMGPUBuffer;
      Query:TPasLLMGPUBuffer;
      Work:TPasLLMGPUBuffer;
      Mix:array[0..2] of TPasLLMGPUKernel;
      Blocks:TPasLLMInt32;
      Skip:boolean;
      function Resolve(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aLayer:TPasLLMInt32;
                       const aName:string;const aControlled:boolean):boolean;
      procedure RecordRouter(const aGPU:TPasLLMBackendGPU;const aInput,aOutput:TPasLLMGPUBuffer);
      function PrepareResidual(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aLayer:TPasLLMInt32;
                               const aVisit:TPasLLMInklingVisit):boolean;
      procedure RecordResidual(const aGPU:TPasLLMBackendGPU;const aOutput:TPasLLMGPUBuffer);
     end;

function H(const aLayer:TPasLLMInt32):string;
begin
 result:=((HF+'layers.')+IntToStr(aLayer))+'.';
end;

function G(const aLayer:TPasLLMInt32):string;
begin
 result:=('blk.'+IntToStr(aLayer))+'.';
end;

procedure Need(const aOk:boolean;const aWhat:string);
begin
 if not aOk then begin
  raise EConvertError.Create('Invalid Inkling '+aWhat);
 end;
end;

function Norm(const aInput,aWeight:TPasLLMFloatDynamicArray;const aEpsilon:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Scale:TPasLLMDouble;
    Index:TPasLLMInt32;
begin

 Need((length(aInput)>0) and ((length(aWeight)=0) or (length(aWeight)=length(aInput))),'normalization dimensions');
 Scale:=0.0;
 for Index:=0 to length(aInput)-1 do begin
  Scale:=Scale+sqr(TPasLLMDouble(aInput[Index]));
 end;
 Scale:=1.0/sqrt((Scale/length(aInput))+aEpsilon);

 result:=nil;
 SetLength(result,length(aInput));
 for Index:=0 to length(aInput)-1 do begin
  if length(aWeight)>0 then begin
   result[Index]:=(aInput[Index]*Scale)*aWeight[Index];
  end else begin
   result[Index]:=aInput[Index]*Scale;
  end;
 end;

end;

function Add(const aLeft,aRight:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Index:TPasLLMInt32;
begin
 Need(length(aLeft)=length(aRight),'residual dimensions');
 result:=nil;
 SetLength(result,length(aLeft));
 for Index:=0 to length(result)-1 do begin
  result[Index]:=aLeft[Index]+aRight[Index];
 end;
end;

// Completed blocks are already normalized. Append a normalized copy of the current residual.
function ResidualBank(const aBlocks:TPasLLMFloatDynamicArrayDynamicArray;const aFirst:TPasLLMInt32;
                      const aCurrent:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArrayDynamicArray;
var Count,Index:TPasLLMInt32;
begin

 // A pass with no completed core blocks uses only its final state.
 Count:=max(0,length(aBlocks)-aFirst);
 result:=nil;
 SetLength(result,Count+1);
 for Index:=0 to Count-1 do begin
  result[Index]:=aBlocks[aFirst+Index];
 end;

 result[Count]:=Norm(aCurrent,nil,1e-6);

end;

// Accumulate products of two FP32 vectors in FP64, in channel order.
{$ifdef fpc}{$push}{$excessprecision off}{$endif}
function ResidualDot(const aValue,aQuery:PPasLLMFloatArray;const aWidth:TPasLLMInt32):TPasLLMDouble;
var Column:TPasLLMInt32;
begin
 result:=0.0;
 for Column:=0 to aWidth-1 do begin
  result:=result+(TPasLLMDouble(aValue^[Column])*TPasLLMDouble(aQuery^[Column]));
 end;
end;
{$ifdef fpc}{$pop}{$endif}

// Each physical block has a learned attention query for its normalized residual inputs.
function Mix(const aQuery:TPasLLMFloatDynamicArray;const aOffset:TPasLLMInt32;
             const aValues:TPasLLMFloatDynamicArrayDynamicArray):TPasLLMFloatDynamicArray;
var Scores:TPasLLMFloatDynamicArray;
    Index,Column,Width:TPasLLMInt32;
    Score,Maximum,Total:TPasLLMDouble;
    Value:TPasLLMFloatDynamicArray;
begin

 Width:=length(aValues[length(aValues)-1]);
 Need((Width>0) and ((aOffset+Width)<=length(aQuery)),'residual query dimensions');
 SetLength(Scores,length(aValues));
 Maximum:=-1e30;

 // Score each source in bank order before taking the softmax.
 for Index:=0 to length(aValues)-1 do begin

  Value:=aValues[Index];
  Need(length(Value)=Width,'residual width');
  Score:=ResidualDot(@Value[0],@aQuery[aOffset],Width);

  Scores[Index]:=Score/sqrt(Width);
  Maximum:=max(Maximum,TPasLLMDouble(Scores[Index]));

 end;

 Total:=0.0;
 for Index:=0 to length(Scores)-1 do begin
  Scores[Index]:=exp(Scores[Index]-Maximum);
  Total:=Total+Scores[Index];
 end;

 result:=nil;
 SetLength(result,Width);
 for Index:=0 to length(aValues)-1 do begin
  Value:=aValues[Index];
  Score:=Scores[Index]/Total;
  for Column:=0 to Width-1 do begin
   result[Column]:=result[Column]+(Score*Value[Column]);
  end;
 end;

end;

{ TPasLLMInklingDecoder }

constructor TPasLLMInklingDecoder.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
var Loop:TPasJSONItemObject;
    Local:TPasJSONItemArray;
    Index,LayerIndex:TPasLLMInt32;
begin

 inherited Create(aWeights,aConfig);

 fWidth:=TPasJSON.GetInt64(fConfig.Properties['hidden_size'],2304);
 fLayers:=TPasJSON.GetInt64(fConfig.Properties['num_hidden_layers'],24);
 fBlock:=TPasJSON.GetInt64(fConfig.Properties['n_layers_per_attn_res_block'],6);
 fTaps:=TPasJSON.GetInt64(fConfig.Properties['sconv_kernel_size'],4);
 fWindow:=TPasJSON.GetInt64(fConfig.Properties['sliding_window_size'],1024);
 fEpsilon:=TPasJSON.GetNumber(fConfig.Properties['rms_norm_eps'],1e-6);
 Loop:=fConfig.Properties['loop_config'] as TPasJSONItemObject;
 if assigned(Loop) then begin
  fStart:=TPasJSON.GetInt64(Loop.Properties['core_start'],6);
  fStop:=TPasJSON.GetInt64(Loop.Properties['core_end'],18);
  fPasses:=TPasJSON.GetInt64(Loop.Properties['num_passes'],3);
 end else begin
  fStart:=TPasJSON.GetInt64(fConfig.Properties['loop_layer_index_start'],6);
  fStop:=TPasJSON.GetInt64(fConfig.Properties['loop_layer_index_end'],18);
  fPasses:=TPasJSON.GetInt64(fConfig.Properties['loop_num_passes'],3);
 end;
 Need((fWidth>0) and (fLayers>0) and (fBlock>0) and (fTaps>0) and (fWindow>0) and
      (fPasses>=1) and (fStart>0) and (fStop>fStart) and (fStop<=fLayers),'loop configuration');

 SetLength(fLocal,fLayers);
 SetLength(fProfiles,fLayers);
 SetLength(fHeadWeights,fLayers);
 SetLength(fPostWeights[2],fLayers);
 SetLength(fPostWeights[3],fLayers);
 SetLength(fInputNorms,fLayers);
 SetLength(fMLPNorms,fLayers);
 SetLength(fExpertScales,fLayers);
 SetLength(fAttentionQueries,fLayers);
 SetLength(fLoopQueries,fLayers);
 SetLength(fMLPQueries,fLayers);
 Local:=fConfig.Properties['local_layer_ids'] as TPasJSONItemArray;
 if assigned(Local) then begin
  for Index:=0 to Local.Count-1 do begin
   LayerIndex:=TPasJSON.GetInt64(Local.Items[Index],-1);
   Need((LayerIndex>=0) and (LayerIndex<fLayers),'local layer number');
   fLocal[LayerIndex]:=1;
  end;
 end else begin
  for Index:=0 to fLayers-1 do begin
   fLocal[Index]:=ord(((Index+1) mod 6)<>0);
  end;
 end;

 Reset;

end;

destructor TPasLLMInklingDecoder.Destroy;
var Index,Axis:TPasLLMInt32;
begin

 ReleaseCaches;
 for Index:=0 to length(fProfiles)-1 do begin
  fWeights.ReleaseState(fProfiles[Index]);
  fWeights.ReleaseState(fPostWeights[2][Index]);
  fWeights.ReleaseState(fPostWeights[3][Index]);
  for Axis:=0 to high(fHeadWeights[Index]) do begin
   fWeights.ReleaseState(fHeadWeights[Index][Axis]);
  end;
 end;
 for Index:=0 to length(fMLPNorms)-1 do begin
  fWeights.ReleaseState(fExpertScales[Index]);
  fWeights.ReleaseState(fMLPNorms[Index]);
  fWeights.ReleaseState(fMLPQueries[Index]);
 end;
 for Index:=0 to length(fInputNorms)-1 do begin
  for Axis:=0 to high(fInputNorms[Index]) do begin
   fWeights.ReleaseState(fInputNorms[Index][Axis]);
  end;
 end;

 inherited Destroy;

end;

// Reset discards the device rings together with their host storage.
procedure TPasLLMInklingDecoder.ReleaseCaches;
var Index,Slot:TPasLLMInt32;
    Cache:PPasLLMInklingCache;
begin

 for Index:=0 to length(fCache)-1 do begin
  Cache:=@fCache[Index];
  fWeights.ReleaseState(Cache^.Keys);
  fWeights.ReleaseState(Cache^.Values);
  for Slot:=0 to length(Cache^.History)-1 do begin
   fWeights.ReleaseState(Cache^.History[Slot]);
  end;
 end;
 fCache:=nil;

end;

procedure TPasLLMInklingDecoder.Reset;
begin
 ReleaseCaches;
 SetLength(fCache,fLayers+((fPasses-1)*(fStop-fStart)));
 fNext:=0;
end;

function TPasLLMInklingDecoder.Name(const aHF,aGG:string):string;
begin
 if fWeights.GGUF then begin
  result:=aGG;
 end else begin
  result:=aHF;
 end;
end;

function TPasLLMInklingDecoder.CachedPositions:TPasLLMInt32;
begin
 result:=fNext;
end;

function TPasLLMInklingDecoder.SlidingCache(const aSlot:TPasLLMInt32):boolean;
var Layer:TPasLLMInt32;
begin
 Layer:=aSlot;
 if Layer>=fLayers then begin
  Layer:=fStart+((Layer-fLayers) mod (fStop-fStart));
 end;
 result:=fLocal[Layer]<>0;
end;

// Attention keeps one verification block beyond its visible window, so only the four filters need per-row copies.
function TPasLLMInklingDecoder.LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates;
var Cache:PPasLLMInklingCache;
    Slot:TPasLLMInt32;
begin

 Cache:=@fCache[aLayer];
 result:=nil;
 SetLength(result,length(Cache^.History));
 for Slot:=0 to length(Cache^.History)-1 do begin
  result[Slot].Values:=Cache^.History[Slot];
  result[Slot].Count:=length(Cache^.History[Slot]);
 end;

end;

function TPasLLMInklingDecoder.MutableStates:TPasLLMLanguageStates;
var Slot,Count:TPasLLMInt32;
    Cache:PPasLLMInklingCache;
begin

 // A reusable checkpoint can outlive an entire sliding window. Include the local KV rings of every pass.
 result:=CollectLayerStates(length(fCache));
 Count:=length(result);
 SetLength(result,Count+(2*length(fCache)));
 for Slot:=0 to length(fCache)-1 do begin
  if SlidingCache(Slot) then begin
   Cache:=@fCache[Slot];
   result[Count].Values:=Cache^.Keys;
   result[Count].Count:=length(Cache^.Keys);
   result[Count+1].Values:=Cache^.Values;
   result[Count+1].Count:=length(Cache^.Values);
   inc(Count,2);
  end;
 end;
 SetLength(result,Count);

end;

procedure TPasLLMInklingDecoder.Truncate(const aPosition:TPasLLMInt32);
var Slot:TPasLLMInt32;
    Cache:PPasLLMInklingCache;
begin

 Need((aPosition>=0) and (aPosition<=fNext),'cached prefix length');

 // The standalone attention kernel also owns a copy of the host KV ring. Restore its contents before a host append.
 for Slot:=0 to length(fCache)-1 do begin
  Cache:=@fCache[Slot];
  if (not Cache^.DeviceAttention) and SlidingCache(Slot) then begin
   fWeights.ReleaseState(Cache^.Keys,true);
   fWeights.ReleaseState(Cache^.Values,true);
  end;
 end;
 fNext:=aPosition;

end;

// All four temporal convolutions keep distinct histories for every visit to a repeated layer.
function TPasLLMInklingDecoder.Convolve(const aLayer,aPosition,aSlot,aHeads:TPasLLMInt32;const aCache:PPasLLMInklingCache;
                                        const aInput,aDynamic:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
const HFNames:array[0..3] of string=('attn.k_sconv','attn.v_sconv','attn_sconv','mlp_sconv');
      GGNames:array[0..3] of string=('attn_k_conv','attn_v_conv','attn_post_conv','ffn_post_conv');
type TPasLLMInklingConvolutionSums=array of TPasLLMDouble;
var History,StaticWeights:TPasLLMFloatDynamicArray;
    Sums:TPasLLMInklingConvolutionSums;
    Row:PPasLLMFloatArray;
    Sum:PPasLLMDouble;
    BaseHF,BaseGG:string;
    Width,Tap,Column,Slot,Head,HeadWidth,First,Stride:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    DynamicWeight:TPasLLMFloat;
    Scale:TPasLLMDouble;
begin

 // Load the static filter and select the layout of its channel weights.
 Width:=length(aInput);
 Stride:=fTaps;
 HeadWidth:=0;
 BaseHF:=H(aLayer)+HFNames[aSlot];
 BaseGG:=G(aLayer)+GGNames[aSlot];
 if (aSlot<2) and (fLocal[aLayer]=0) then begin
  StaticWeights:=fWeights.Read(Name(BaseHF+'.static_w',BaseGG+'.weight'));
  Need((aHeads>0) and (Width>=aHeads) and ((Width mod aHeads)=0) and
       (length(aDynamic)=(TPasLLMInt64(aHeads)*fTaps)),'dynamic convolution width');
  HeadWidth:=Width div aHeads;
  if not fWeights.GGUF then begin
   Stride:=1;
  end;
  Scale:=1.0/sqrt((2*fTaps)+1);
 end else begin
  StaticWeights:=fWeights.Read(Name(BaseHF+'.weight',BaseGG+'.weight'));
  Scale:=1.0/sqrt(fTaps+1);
 end;
 Need((Width>0) and (length(StaticWeights)=(TPasLLMInt64(Width)*fTaps)),'convolution weight shape');

 // Append the current row before visiting the available taps from newest to oldest.
 if (aSlot>=2) and aCache^.DevicePost[aSlot] then begin
  fWeights.ReleaseState(aCache^.History[aSlot],true);
  aCache^.DevicePost[aSlot]:=false;
 end;
 History:=aCache^.History[aSlot];
 if length(History)=0 then begin
  SetLength(History,length(StaticWeights));
  aCache^.History[aSlot]:=History;
 end;
 Slot:=aPosition mod fTaps;
 Move(aInput[0],History[TPasLLMSizeInt(Slot)*Width],TPasLLMSizeInt(Width)*SizeOf(TPasLLMFloat));

 // Keep one double accumulator per channel so each ring row can be read in sequence.
 SetLength(Sums,Width);
 for Column:=0 to Width-1 do begin
  Sums[Column]:=aInput[Column];
 end;

 for Tap:=0 to min(aPosition,fTaps-1) do begin

  Row:=@History[TPasLLMSizeInt(Slot)*Width];
  if Stride=1 then begin
   Index:=TPasLLMSizeInt(Tap)*Width;
  end else begin
   Index:=(fTaps-1)-Tap;
  end;

  // The key and value filters of a full-attention layer have one extra weight per head and tap.
  if HeadWidth>0 then begin
   First:=0;
   for Head:=0 to aHeads-1 do begin

    DynamicWeight:=aDynamic[(TPasLLMSizeInt(Head)*fTaps)+Tap];
    for Column:=First to (First+HeadWidth)-1 do begin
     Sum:=@Sums[Column];
     Sum^:=Sum^+(Row^[Column]*(StaticWeights[Index]+DynamicWeight));
     inc(Index,Stride);
    end;
    inc(First,HeadWidth);

   end;
  end else begin
   for Column:=0 to Width-1 do begin
    Sum:=@Sums[Column];
    Sum^:=Sum^+(Row^[Column]*StaticWeights[Index]);
    inc(Index,Stride);
   end;
  end;

  // Wrap once per history row.
  if Slot=0 then begin
   Slot:=fTaps;
  end;
  dec(Slot);

 end;

 // Apply the shared normalization after all available taps.
 result:=nil;
 SetLength(result,Width);
 for Column:=0 to Width-1 do begin
  result[Column]:=Sums[Column]*Scale;
 end;

end;

// Clip per head after applying any learned scales. Full attention also scales queries with context length.
procedure Clip(var aValues:TPasLLMFloatDynamicArray;const aWeights:TPasLLMFloatDynamicArray;
               const aDim:TPasLLMInt32;const aThreshold,aTau:TPasLLMFloat);
var Head,Column,Index:TPasLLMInt32;
    Energy,Factor:TPasLLMDouble;
begin

 Need((aDim>0) and ((length(aValues) mod aDim)=0) and
      ((length(aWeights)=0) or (length(aWeights)=length(aValues))),'head clipping shape');
 for Head:=0 to (length(aValues) div aDim)-1 do begin

  Energy:=0.0;
  for Column:=0 to aDim-1 do begin
   Index:=(Head*aDim)+Column;
   if length(aWeights)>0 then begin
    aValues[Index]:=aValues[Index]*aWeights[Index];
   end;
   Energy:=Energy+sqr(TPasLLMDouble(aValues[Index]));
  end;
  Factor:=aTau*min(1.0,aThreshold/(sqrt(Energy)+1e-6));
  for Column:=0 to aDim-1 do begin
   Index:=(Head*aDim)+Column;
   aValues[Index]:=aValues[Index]*Factor;
  end;

 end;

end;

// Grow sliding rings through the visible window and the longest uncommitted suffix.
function TPasLLMInklingDecoder.AttentionCapacity(const aLayer,aPosition,aWidth:TPasLLMInt32;const aCache:PPasLLMInklingCache):TPasLLMInt32;
var Capacity,Limit:TPasLLMInt64;
begin

 result:=length(aCache^.Keys) div aWidth;
 Limit:=high(TPasLLMInt32);
 if fLocal[aLayer]<>0 then begin
  Limit:=min(Limit,TPasLLMInt64(fWindow)+PasLLMVerifyBlockLimit);
 end;
 if (result<=aPosition) and (result<Limit) then begin
  Capacity:=max(TPasLLMInt64(aPosition)+1,(TPasLLMInt64(result)*2)+1);
  Capacity:=min(Capacity,Limit);
  Need((Capacity<=high(TPasLLMInt32)) and (Capacity*aWidth<=high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)),'attention cache size');

  result:=Capacity;
 end;

end;

// Preserve the preceding rows when the device owns the current ring.
procedure TPasLLMInklingDecoder.ResizeHostCache(const aCount:TPasLLMSizeInt;const aCache:PPasLLMInklingCache);
begin
 if length(aCache^.Keys)<>aCount then begin
  fWeights.ReleaseState(aCache^.Keys,aCache^.DeviceAttention);
  fWeights.ReleaseState(aCache^.Values,aCache^.DeviceAttention);
  SetLength(aCache^.Keys,aCount);
  SetLength(aCache^.Values,aCount);
 end;
end;

type TPasLLMInklingPostFilter=record
      Weights:TPasLLMGPUBuffer;
      History:TPasLLMGPUBuffer;
      Kernel:TPasLLMGPUKernel;
      Width:TPasLLMInt32;
      Taps:TPasLLMInt32;
      Scale:TPasLLMFloat;
      ScaleLow:TPasLLMFloat;
      function Resolve(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aLayer,aSlot,aWidth:TPasLLMInt32;
                       const aCache:PPasLLMInklingCache):boolean;
      procedure RecordFilter(const aGPU:TPasLLMBackendGPU;const aData:TPasLLMGPUBuffer;const aPosition:TPasLLMInt32);
     end;

function TPasLLMInklingPostFilter.Resolve(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aLayer,aSlot,aWidth:TPasLLMInt32;
                                          const aCache:PPasLLMInklingCache):boolean;
const HFNames:array[2..3] of string=('attn_sconv.weight','mlp_sconv.weight');
      GGNames:array[2..3] of string=('attn_post_conv.weight','ffn_post_conv.weight');
var Parameters:PPasLLMFloatDynamicArray;
    Count:TPasLLMInt64;
    FullScale:TPasLLMDouble;
begin

 result:=false;
 Width:=aWidth;
 Taps:=aDecoder.fTaps;
 Count:=TPasLLMInt64(Width)*Taps;
 if (Width<>aDecoder.fWidth) or (Count>min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) then begin
  exit;
 end;

 // The static filter belongs to the physical layer, its history to the individual visit.
 Parameters:=@aDecoder.fPostWeights[aSlot][aLayer];
 if not assigned(Parameters^) then begin
  Parameters^:=aDecoder.fWeights.Read(aDecoder.Name(H(aLayer)+HFNames[aSlot],G(aLayer)+GGNames[aSlot]));
 end;
 Need(length(Parameters^)=Count,'post-convolution weight shape');
 Weights:=aDecoder.fWeights.StateBuffer(aContext,Parameters^,false);
 if not assigned(Weights) then begin
  exit;
 end;

 if not assigned(aCache^.History[aSlot]) then begin
  SetLength(aCache^.History[aSlot],Count);
 end;
 History:=aDecoder.fWeights.StateBuffer(aContext,aCache^.History[aSlot]);
 if not assigned(History) then begin
  exit;
 end;
 aCache^.DevicePost[aSlot]:=true;
 FullScale:=1.0/sqrt(Taps+1);
 Scale:=FullScale;
 ScaleLow:=FullScale-Scale;
 Kernel:=aContext.GetKernel('inklingpost',[],[]);
 result:=true;

end;

procedure TPasLLMInklingPostFilter.RecordFilter(const aGPU:TPasLLMBackendGPU;const aData:TPasLLMGPUBuffer;const aPosition:TPasLLMInt32);
begin
 aGPU.RecordKernel(Kernel,[aData,Weights,History],['width','taps','position','scale','scaleLow'],
                   [Width,Taps,aPosition,PPasLLMUInt32(@Scale)^,PPasLLMUInt32(@ScaleLow)^],min(65535,1+((Width-1) div 256)));
end;

type TPasLLMInklingProjection=record
      Name:string;
      InputIndex:TPasLLMInt32;
      Output:PPasLLMFloatDynamicArray;
      Matrix:TPasLLMPackedMatrix;
      Dense:TPasLLMGPUBuffer;
      Kernel:TPasLLMGPUKernel;
      Rows:TPasLLMInt32;
      Offset:TPasLLMInt32;
     end;
     PPasLLMInklingProjection=^TPasLLMInklingProjection;
     TPasLLMInklingProjections=array[0..7] of TPasLLMInklingProjection;
     TPasLLMInklingAttentionBatch=record
      Projected:TPasLLMGPUBuffer;
      Tiles:TPasLLMGPUBuffer;
      Merged:TPasLLMGPUBuffer;
      Keys:TPasLLMGPUBuffer;
      Values:TPasLLMGPUBuffer;
      PreviousKeys:TPasLLMGPUBuffer;
      PreviousValues:TPasLLMGPUBuffer;
      NewKeys:TPasLLMFloatDynamicArray;
      NewValues:TPasLLMFloatDynamicArray;
      PreviousCount:TPasLLMInt32;
      Grow:TPasLLMGPUKernel;
      Bias:TPasLLMGPUBuffer;
      History:array[0..1] of TPasLLMGPUBuffer;
      Weights:array[0..3] of TPasLLMGPUBuffer;
      Matrix:TPasLLMPackedMatrix;
      Dense:TPasLLMGPUBuffer;
      Project:TPasLLMGPUKernel;
      PrepareHead:array[0..2] of TPasLLMGPUKernel;
      Attend:TPasLLMGPUKernel;
      Merge:TPasLLMGPUKernel;
      Rows:TPasLLMInt32;
      Heads:TPasLLMInt32;
      KVHeads:TPasLLMInt32;
      Width:TPasLLMInt32;
      Relative:TPasLLMInt32;
      Extent:TPasLLMInt32;
      First:TPasLLMInt32;
      Visible:TPasLLMInt32;
      Capacity:TPasLLMInt32;
      TileCount:TPasLLMInt32;
      Scale:TPasLLMFloat;
      Tau:TPasLLMFloat;
      ChannelStride:TPasLLMInt32;
      TapFirst:TPasLLMInt32;
      TapStride:TPasLLMInt32;
      Threshold:TPasLLMFloat;
      RelativeThreshold:TPasLLMFloat;
      procedure FinishGrowth(const aWeights:TPasLLMLanguageWeights;const aCache:PPasLLMInklingCache;const aCommit:boolean);
      function ResolveOutput(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aName:string;
                             const aLayer,aPosition,aScratch:TPasLLMInt32;const aCache:PPasLLMInklingCache):boolean;
      procedure RecordOutput(const aWeights:TPasLLMLanguageWeights;const aGPU:TPasLLMBackendGPU;const aInputs:TPasLLMGPUBuffer;
                             const aKVGap:TPasLLMInt32);
      function Resolve(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aLayer,aPosition,aTotal:TPasLLMInt32;
                       const aCache:PPasLLMInklingCache;const aProjections:TPasLLMInklingProjections):boolean;
      procedure RecordAttention(const aDecoder:TPasLLMInklingDecoder;const aGPU:TPasLLMBackendGPU;const aPosition:TPasLLMInt32;
                                const aProjections:TPasLLMInklingProjections);
     end;

// Retain the completed normalized blocks and the optional skip and controller message for this visit.
function TPasLLMInklingRouterBatch.PrepareResidual(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aLayer:TPasLLMInt32;
                                                   const aVisit:TPasLLMInklingVisit):boolean;
var PackedRows:TPasLLMFloatDynamicArray;
    Index,Offset:TPasLLMInt32;
    Limit:TPasLLMInt64;
begin

 result:=false;
 Blocks:=length(aVisit.Blocks);
 Skip:=assigned(aVisit.Skip);
 if (Blocks=0) or (Blocks>=128) or (not Resolve(aDecoder,aContext,aLayer,aDecoder.Name(H(aLayer)+'mlp.gate.weight',G(aLayer)+'ffn_gate_inp.weight'),
                                  assigned(aVisit.Message))) then begin
  exit;
 end;

 Limit:=min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat));
 if (((TPasLLMInt64(Width)*3)+Blocks+1)>Limit) or (((TPasLLMInt64(Width)*2)+Rows)>Limit) or
    ((TPasLLMInt64(Width)*(Blocks+ord(Skip)+ord(Controlled)))>Limit) then begin
  exit;
 end;
 Work:=aDecoder.fWeights.Scratch(aContext,10,(3*Width)+(Blocks+1),true);
 Query:=aDecoder.fWeights.StateBuffer(aContext,aDecoder.fMLPQueries[aLayer],false);
 if (not assigned(Work)) or (not assigned(Query)) or (Controlled and (not Controls.Workspace(aDecoder.fWeights,aContext,11,true))) then begin
  exit;
 end;
 if not aDecoder.fWeights.TryPrepareReadback(aContext,(2*Width)+Rows) then begin
  exit;
 end;

 // Each optional row immediately follows the last completed block.
 SetLength(PackedRows,Width*(Blocks+ord(Skip)+ord(Controlled)));
 Offset:=0;
 for Index:=0 to Blocks-1 do begin
  Need(length(aVisit.Blocks[Index])=Width,'residual block width');
  Move(aVisit.Blocks[Index][0],PackedRows[Offset],Width*SizeOf(TPasLLMFloat));
  inc(Offset,Width);
 end;
 if Skip then begin
  Need(length(aVisit.Skip)=Width,'residual skip width');
  Move(aVisit.Skip[0],PackedRows[Offset],Width*SizeOf(TPasLLMFloat));
  inc(Offset,Width);
 end;
 if Controlled then begin
  Need(length(aVisit.Message)=Width,'residual message width');
  Move(aVisit.Message[0],PackedRows[Offset],Width*SizeOf(TPasLLMFloat));
 end;
 Bank:=aDecoder.fWeights.UploadVector(aContext,3,PackedRows,true);
 if not assigned(Bank) then begin
  exit;
 end;

 for Index:=0 to length(Mix)-1 do begin
  Mix[Index]:=aContext.GetKernel('inklingresidual',['operation'],[Index]);
 end;
 result:=true;

end;

procedure TPasLLMInklingRouterBatch.RecordResidual(const aGPU:TPasLLMBackendGPU;const aOutput:TPasLLMGPUBuffer);
var Groups:array[0..2] of TPasLLMUInt32;
    Index:TPasLLMInt32;
    BankEpsilon:TPasLLMFloat;
begin

 Groups[0]:=1;
 Groups[1]:=Blocks+1;
 Groups[2]:=min(65535,1+((Width-1) div 128));
 BankEpsilon:=1e-6;
 for Index:=0 to length(Mix)-1 do begin
  aGPU.RecordKernel(Mix[Index],[aOutput,Bank,Query,Work],['width','blocks','residualOffset','hasSkip','hasMessage','epsilon'],
                    [Width,Blocks,Width+Rows,ord(Skip),ord(Controlled),PPasLLMUInt32(@BankEpsilon)^],Groups[Index]);
 end;
 RecordRouter(aGPU,Work,aOutput);

end;

// Both device paths attend to the same ring and finish with the same resident projection.
function TPasLLMInklingAttentionBatch.ResolveOutput(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aName:string;
                                                    const aLayer,aPosition,aScratch:TPasLLMInt32;const aCache:PPasLLMInklingCache):boolean;
var ModelWeights:TPasLLMLanguageWeights;
    QueryWidth:TPasLLMInt32;
    Limit,TileFloats,CacheFloats:TPasLLMInt64;
begin

 result:=false;
 ModelWeights:=aDecoder.fWeights;
 Limit:=min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat));
 TileCount:=1+((Visible-1) div 32);
 TileFloats:=(TPasLLMInt64(Heads)*TileCount)*(TPasLLMInt64(Width)+2);
 if (Heads>65535) or (TileCount>65535) or (TileFloats>Limit) or (length(aDecoder.fProfiles[aLayer])>Limit) then begin
  exit;
 end;

 QueryWidth:=Width*Heads;
 Matrix:=ModelWeights.CachedMatrix(aName);
 if assigned(Matrix) then begin
  if Matrix.PermutedHeads or (Matrix.Width<>QueryWidth) then begin
   exit;
  end;
  Rows:=Matrix.Rows;
  Project:=Matrix.ProjectionKernel(aContext);
 end else begin
  Dense:=ModelWeights.CachedDenseMatrix(aName,QueryWidth,Rows);
  if (not assigned(Dense)) or (Rows>(65535*4)) then begin
   exit;
  end;
  Project:=aContext.GetKernel('condvector',[],[]);
 end;

 // The fused batch uses separate scratch while the projection controllers are live.
 Tiles:=ModelWeights.Scratch(aContext,aScratch,TileFloats,true);
 Merged:=ModelWeights.Scratch(aContext,aScratch+1,QueryWidth,true);
 Bias:=ModelWeights.StateBuffer(aContext,aDecoder.fProfiles[aLayer],false);
 if (not assigned(Tiles)) or (not assigned(Merged)) or (not assigned(Bias)) then begin
  exit;
 end;

 Capacity:=aDecoder.AttentionCapacity(aLayer,aPosition,KVHeads*Width,aCache);
 CacheFloats:=(TPasLLMInt64(Capacity)*KVHeads)*Width;
 if CacheFloats>Limit then begin
  exit;
 end;

 // The old pair stays current until the attention submission has completed.
 if aCache^.DeviceAttention and (length(aCache^.Keys)<CacheFloats) then begin

  PreviousKeys:=ModelWeights.StateBuffer(aContext,aCache^.Keys);
  PreviousValues:=ModelWeights.StateBuffer(aContext,aCache^.Values);
  if (not assigned(PreviousKeys)) or (not assigned(PreviousValues)) then begin
   exit;
  end;

  Grow:=aContext.GetKernel('inklingcachegrow',[],[]);
  PreviousCount:=length(aCache^.Keys);
  SetLength(NewKeys,CacheFloats);
  SetLength(NewValues,CacheFloats);
  Keys:=ModelWeights.StateBuffer(aContext,NewKeys,true,false);
  if not assigned(Keys) then begin
   exit;
  end;
  Values:=ModelWeights.StateBuffer(aContext,NewValues,true,false);

 end else begin

  aDecoder.ResizeHostCache(CacheFloats,aCache);
  Keys:=ModelWeights.StateBuffer(aContext,aCache^.Keys);
  Values:=ModelWeights.StateBuffer(aContext,aCache^.Values);

 end;
 if (not assigned(Keys)) or (not assigned(Values)) then begin
  exit;
 end;

 Attend:=aContext.GetKernel('inklingattention',[],[]);
 Merge:=aContext.GetKernel('attentionmerge',[],[]);
 result:=true;

end;

// Publish both replacements together after submit, or discard the uncommitted pair.
procedure TPasLLMInklingAttentionBatch.FinishGrowth(const aWeights:TPasLLMLanguageWeights;const aCache:PPasLLMInklingCache;const aCommit:boolean);
begin
 if assigned(NewKeys) then begin

  if aCommit then begin
   aWeights.ReleaseState(aCache^.Keys);
   aWeights.ReleaseState(aCache^.Values);
   aCache^.Keys:=NewKeys;
   aCache^.Values:=NewValues;
  end else begin
   aWeights.ReleaseState(NewKeys);
   aWeights.ReleaseState(NewValues);
  end;

  NewKeys:=nil;
  NewValues:=nil;

 end;
end;

// Resolve every resource before recording the first projection.
function TPasLLMInklingAttentionBatch.Resolve(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aLayer,aPosition,aTotal:TPasLLMInt32;
                                              const aCache:PPasLLMInklingCache;const aProjections:TPasLLMInklingProjections):boolean;
const HFNames:array[0..3] of string=('q_l2_clip.scale','rel_l2_clip.scale','k_sconv.weight','v_sconv.weight');
      GGNames:array[0..3] of string=('attn_q_clip.weight','attn_rel_clip.weight','attn_k_conv.weight','attn_v_conv.weight');
var Host:TPasLLMLanguageWeights;
    Parameters:PPasLLMInklingHeadWeights;
    Name:string;
    Index,KVWidth,FloorPos:TPasLLMInt32;
    Dynamic:boolean;
    Limit,FilterSize:TPasLLMInt64;
begin

 result:=false;
 Dynamic:=aDecoder.fLocal[aLayer]=0;

 // The head kernel assigns one lane per channel. Larger rows use the ordinary attention path.
 Heads:=aProjections[5].Rows;
 KVWidth:=aProjections[1].Rows;
 if (Heads<=0) or (Heads>65535) or ((aProjections[0].Rows mod Heads)<>0) or
    ((aProjections[3].Rows mod Heads)<>0) then begin
  exit;
 end;
 Width:=aProjections[0].Rows div Heads;
 Relative:=aProjections[3].Rows div Heads;
 if (Width<1) or (Width>128) or (Relative<1) or (Relative>128) or (KVWidth<Width) or ((KVWidth mod Width)<>0) or
    (aProjections[2].Rows<>KVWidth) or (aProjections[4].Rows<>aProjections[0].Rows) then begin
  exit;
 end;
 KVHeads:=KVWidth div Width;
 if ((Heads mod KVHeads)<>0) or ((length(aDecoder.fProfiles[aLayer]) mod Relative)<>0) then begin
  exit;
 end;
 Extent:=length(aDecoder.fProfiles[aLayer]) div Relative;
 Limit:=min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat));
 if Dynamic then begin
  First:=0;
  if (aProjections[6].Rows<>(TPasLLMInt64(KVHeads)*aDecoder.fTaps)) or (aProjections[7].Rows<>aProjections[6].Rows) then begin
   exit;
  end;
 end else begin
  First:=max(0,(aPosition-aDecoder.fWindow)+1);
 end;
 Visible:=(aPosition-First)+1;
 FilterSize:=TPasLLMInt64(KVWidth)*aDecoder.fTaps;
 if (Extent<=0) or (FilterSize>Limit) then begin
  exit;
 end;

 // The output projection has to fit in the same submission as the attention tiles.
 Host:=aDecoder.fWeights;
 Name:=aDecoder.Name(H(aLayer)+'attn.wo_ud.weight',G(aLayer)+'attn_output.weight');
 if not ResolveOutput(aDecoder,aContext,Name,aLayer,aPosition,8,aCache) then begin
  exit;
 end;

 Projected:=Host.Scratch(aContext,7,aTotal,true);
 if not assigned(Projected) then begin
  exit;
 end;

 // Retain a stable host array for each immutable device parameter.
 Parameters:=@aDecoder.fHeadWeights[aLayer];
 for Index:=0 to high(Weights) do begin
  if not assigned(Parameters^[Index]) then begin
   Name:=HFNames[Index];
   if Dynamic and (Index>=2) then begin
    if Index=2 then begin
     Name:='k_sconv.static_w';
    end else begin
     Name:='v_sconv.static_w';
    end;
   end;
   Parameters^[Index]:=Host.Read(aDecoder.Name(H(aLayer)+'attn.'+Name,G(aLayer)+GGNames[Index]));
  end;
 end;
 if (length(Parameters^[0])<>aProjections[0].Rows) or (length(Parameters^[1])<>aProjections[3].Rows) or
    (length(Parameters^[2])<>FilterSize) or (length(Parameters^[3])<>FilterSize) then begin
  exit;
 end;
 for Index:=0 to high(Weights) do begin
  Weights[Index]:=Host.StateBuffer(aContext,Parameters^[Index],false);
  if not assigned(Weights[Index]) then begin
   exit;
  end;
 end;

 // Growth and placement changes preserve mutable device rows before a CPU visit.
 aCache^.DeviceAttention:=true;
 for Index:=0 to high(History) do begin
  if not assigned(aCache^.History[Index]) then begin
   SetLength(aCache^.History[Index],FilterSize);
  end;
  History[Index]:=Host.StateBuffer(aContext,aCache^.History[Index]);
  if not assigned(History[Index]) then begin
   exit;
  end;
 end;

 // Clipping and convolution precede the existing tile reduction and output projection.
 ChannelStride:=aDecoder.fTaps;
 TapFirst:=aDecoder.fTaps-1;
 TapStride:=-1;
 if Dynamic then begin
  if not Host.GGUF then begin
   ChannelStride:=1;
   TapFirst:=0;
   TapStride:=KVWidth;
  end;
  Scale:=1.0/sqrt((2*aDecoder.fTaps)+1);
  FloorPos:=TPasJSON.GetInt64(aDecoder.fConfig.Properties['log_scaling_n_floor'],8192);
  Need(FloorPos>0,'log scaling floor');
  Tau:=1.0+(TPasJSON.GetNumber(aDecoder.fConfig.Properties['log_scaling_alpha'],0.1)*ln(max(1.0,TPasLLMDouble(aPosition+1)/FloorPos)));
 end else begin
  Scale:=1.0/sqrt(aDecoder.fTaps+1);
  Tau:=1.0;
 end;
 Threshold:=TPasJSON.GetNumber(aDecoder.fConfig.Properties['qk_l2_clip_threshold'],2.0*sqrt(Width));
 RelativeThreshold:=TPasJSON.GetNumber(aDecoder.fConfig.Properties['rel_l2_clip_threshold'],8.0);
 for Index:=0 to high(PrepareHead) do begin
  PrepareHead[Index]:=aContext.GetKernel('inklinghead',['operation','dynamicTaps'],[Index,ord(Dynamic and (Index<>0))]);
 end;
 result:=true;

end;

procedure TPasLLMInklingAttentionBatch.RecordAttention(const aDecoder:TPasLLMInklingDecoder;const aGPU:TPasLLMBackendGPU;const aPosition:TPasLLMInt32;
                                                       const aProjections:TPasLLMInklingProjections);
var Index,CacheOffset:TPasLLMInt32;
    Ring:TPasLLMGPUBuffer;
begin

 // Copy the valid prefix and initialize the entire tail before the current row is appended.
 if assigned(NewKeys) then begin
  aGPU.RecordKernel(Grow,[PreviousKeys,PreviousValues,Keys,Values],['used','count'],
                    [PreviousCount,length(NewKeys)],min(65535,1+((length(NewKeys)-1) div 256)));
 end;

 // Q and R stay in place. Each K/V head writes its own history and normalized cache row.
 aGPU.RecordKernel(PrepareHead[0],[Projected,Weights[0],Projected,Projected],['width','offset','threshold','tau'],
                   [Width,0,PPasLLMUInt32(@Threshold)^,PPasLLMUInt32(@Tau)^],Heads,1,1,false);
 aGPU.RecordKernel(PrepareHead[0],[Projected,Weights[1],Projected,Projected],['width','offset','threshold','tau'],
                   [Relative,aProjections[3].Offset,PPasLLMUInt32(@RelativeThreshold)^,PPasLLMUInt32(@Tau)^],Heads,1,1,false);
 CacheOffset:=(aPosition mod Capacity)*aProjections[1].Rows;
 for Index:=0 to high(History) do begin
  if Index=0 then begin
   Ring:=Keys;
  end else begin
   Ring:=Values;
  end;
  aGPU.RecordKernel(PrepareHead[Index+1],[Projected,Weights[Index+2],History[Index],Ring],
                    ['width','offset','taps','position','cacheOffset','scale','threshold','tau','epsilon','tapOffset','channelStride','tapFirst','tapStride'],
                    [Width,aProjections[Index+1].Offset,aDecoder.fTaps,aPosition,CacheOffset,PPasLLMUInt32(@Scale)^,
                     PPasLLMUInt32(@Threshold)^,$3f800000,PPasLLMUInt32(@aDecoder.fEpsilon)^,aProjections[6+Index].Offset,
                     ChannelStride,TapFirst,TPasLLMUInt32(TapStride)],KVHeads,1,1,Index=high(History));
 end;

 // Projected K and V occupy the gap between Q and the relative features.
 RecordOutput(aDecoder.fWeights,aGPU,Projected,2*aProjections[1].Rows);

end;

procedure TPasLLMInklingAttentionBatch.RecordOutput(const aWeights:TPasLLMLanguageWeights;const aGPU:TPasLLMBackendGPU;const aInputs:TPasLLMGPUBuffer;
                                                    const aKVGap:TPasLLMInt32);
var LagStride,FeatureStride:TPasLLMInt32;
begin

 // HF stores a row per feature, GGUF a row per lag.
 if aWeights.GGUF then begin
  LagStride:=Relative;
  FeatureStride:=1;
 end else begin
  LagStride:=1;
  FeatureStride:=Extent;
 end;
 aGPU.RecordKernel(Attend,[aInputs,Keys,Values,Bias,Tiles],
                   ['heads','kvHeads','width','relative','extent','lagStride','featureStride','first','visible','capacity','kvGap'],
                   [Heads,KVHeads,Width,Relative,Extent,LagStride,FeatureStride,First,Visible,Capacity,aKVGap],Heads,TileCount);
 aGPU.RecordKernel(Merge,[Tiles,Merged],['headDim','heads','count'],[Width,Heads,TileCount],Heads);

 if assigned(Matrix) then begin
  Matrix.RecordProjection(aGPU,Project,Merged,aWeights.VectorOutput);
 end else begin
  aGPU.RecordKernel(Project,[Merged,Dense,aWeights.VectorOutput],['depth','count','branches','floatWeights'],
                    [Heads*Width,Rows,1,1],(Rows+3) div 4);
 end;

end;

// Device-side ranks select rows of the two resident expert banks.
type TPasLLMInklingExpertBatch=record
      Banks:TPasLLMPackedExpertBanks;
      Meta:TPasLLMGPUBuffer;
      Parameters:TPasLLMGPUBuffer;
      Raw:TPasLLMGPUBuffer;
      Branches:TPasLLMGPUBuffer;
      Select:TPasLLMGPUKernel;
      Gate:TPasLLMGPUKernel;
      Activate:TPasLLMGPUKernel;
      Down:TPasLLMGPUKernel;
      Mix:TPasLLMGPUKernel;
      Width:TPasLLMInt32;
      Inner:TPasLLMInt32;
      Count:TPasLLMInt32;
      Top:TPasLLMInt32;
      RouteScale:TPasLLMFloat;
      GateCap:TPasLLMFloat;
      UpCap:TPasLLMFloat;
      function Resolve(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aLayer,aCount:TPasLLMInt32):boolean;
      procedure RecordExperts(const aGPU:TPasLLMBackendGPU;const aOutput:TPasLLMGPUBuffer);
     end;

function TPasLLMInklingExpertBatch.Resolve(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;
                                          const aLayer,aCount:TPasLLMInt32):boolean;
const Names:array[0..2] of string=('exp_probs_b.bias','ffn_gate_up_exps.scale','ffn_down_exps.scale');
var Part,Expert:TPasLLMInt32;
    Values,Vector:TPasLLMFloatDynamicArray;
    Name:string;
begin

 result:=false;
 if not assigned(Banks) then begin
  exit;
 end;
 Count:=aCount;
 Top:=TPasJSON.GetInt64(aDecoder.fConfig.Properties['num_experts_per_tok'],8);
 Width:=Banks.Matrix(1)^.Rows;
 Inner:=Banks.Matrix(0)^.Rows div 2;
 if (Count<>length(Banks.Matrix(0)^.Views)) or (Top<1) or (Top>min(Count,8)) then begin
  exit;
 end;

 RouteScale:=TPasJSON.GetNumber(aDecoder.fConfig.Properties['route_scale'],8.0);
 GateCap:=TPasJSON.GetNumber(aDecoder.fConfig.Properties['mlp_gate_softcap'],4.0);
 UpCap:=TPasJSON.GetNumber(aDecoder.fConfig.Properties['mlp_up_softcap'],25.0);
 Need((GateCap>0.0) and (UpCap>0.0),'expert activation softcap');

 // The router bias and both outer scales stay in expert-ID order across visits.
 if not assigned(aDecoder.fExpertScales[aLayer]) then begin
  SetLength(Values,3*Count);
  for Part:=0 to length(Names)-1 do begin
   Name:=G(aLayer)+Names[Part];
   if (Part=0) or aDecoder.fWeights.Has(Name) then begin
    Vector:=aDecoder.fWeights.Read(Name);
    Need(length(Vector)=Count,'expert bank scale dimensions');
    Move(Vector[0],Values[Part*Count],Count*SizeOf(TPasLLMFloat));
   end else begin
    for Expert:=0 to Count-1 do begin
     Values[(Part*Count)+Expert]:=1.0;
    end;
   end;
  end;
  aDecoder.fExpertScales[aLayer]:=Values;
 end;

 Meta:=aDecoder.fWeights.StateBuffer(aContext,aDecoder.fExpertScales[aLayer],false);
 Parameters:=aDecoder.fWeights.Scratch(aContext,14,4*Top,true);
 Raw:=aDecoder.fWeights.Scratch(aContext,15,(2*Inner)*Top,true);
 Branches:=aDecoder.fWeights.Scratch(aContext,16,Width*Top,true);
 if (not assigned(Meta)) or (not assigned(Parameters)) or (not assigned(Raw)) or (not assigned(Branches)) then begin
  exit;
 end;

 Select:=aContext.GetKernel('inklingselect',[],[]);
 Gate:=aContext.GetKernel('inklingbank',[],[]);
 Activate:=aContext.GetKernel('inklingexpert',[],[]);
 Down:=aContext.GetKernel('inklingbank',['slicedInput'],[1]);
 Mix:=aContext.GetKernel('inklingexpert',['mixExperts'],[1]);
 result:=true;

end;

procedure TPasLLMInklingExpertBatch.RecordExperts(const aGPU:TPasLLMBackendGPU;const aOutput:TPasLLMGPUBuffer);
var Bank:PPasLLMPackedExpertBank;
begin

 aGPU.RecordKernel(Select,[aOutput,Meta,Parameters],['width','count','topCount','routeScale'],
                   [Width,Count,Top,PPasLLMUInt32(@RouteScale)^],1);

 Bank:=Banks.Matrix(0);
 aGPU.RecordKernel(Gate,[aOutput,Bank^.Buffer,Parameters,Raw],['blocks','blockBytes','rows','topCount'],
                   [Bank^.Blocks,Bank^.BlockBytes,Bank^.Rows,Top],Bank^.Rows,Top);
 aGPU.RecordKernel(Activate,[Raw,Parameters,Raw],['width','gateCap','upCap'],
                   [Inner,PPasLLMUInt32(@GateCap)^,PPasLLMUInt32(@UpCap)^],(Inner+255) div 256,Top);

 Bank:=Banks.Matrix(1);
 aGPU.RecordKernel(Down,[Raw,Bank^.Buffer,Parameters,Branches],['blocks','blockBytes','rows','topCount','inputStride'],
                   [Bank^.Blocks,Bank^.BlockBytes,Bank^.Rows,Top,2*Inner],Bank^.Rows,Top);
 aGPU.RecordKernel(Mix,[Branches,Parameters,aOutput],['width','experts'],[Width,Top],(Width+255) div 256);

end;

// Full attention predicts its convolution taps from the same normalized key and value inputs.
function TPasLLMInklingDecoder.AttentionWeight(const aLayer,aProjection:TPasLLMInt32):string;
const HFNames:array[0..7] of string=('wq_du.weight','wk_dv.weight','wv_dv.weight','wr_du.weight','gate_attn.weight',
                                    'attn_sink_proj.weight','k_sconv.weight_proj','v_sconv.weight_proj');
      GGNames:array[0..7] of string=('attn_q.weight','attn_k.weight','attn_v.weight','attn_rel.weight','attn_gate.weight',
                                    'attn_sink_proj.weight','attn_k_conv_proj.weight','attn_v_conv_proj.weight');
begin
 result:=Name((H(aLayer)+'attn.')+HFNames[aProjection],G(aLayer)+GGNames[aProjection]);
end;

// Local attention shares one norm across its axes. Full attention learns three distinct norms.
function TPasLLMInklingDecoder.AttentionNorm(const aLayer,aAxis:TPasLLMInt32):TPasLLMFloatDynamicArray;
const Axes:array[0..2] of string=('q','k','v');
var Slot:TPasLLMInt32;
    Weight:string;
begin

 Slot:=aAxis;
 if fLocal[aLayer]<>0 then begin
  Slot:=0;
 end;
 if not assigned(fInputNorms[aLayer][Slot]) then begin
  if fLocal[aLayer]<>0 then begin
   Weight:=Name(H(aLayer)+'attn_norm.weight',G(aLayer)+'attn_norm.weight');
  end else begin
   Weight:=Name((H(aLayer)+Axes[Slot])+'_input_norm.weight',((G(aLayer)+'attn_')+Axes[Slot])+'_inp_norm.weight');
  end;
  fInputNorms[aLayer][Slot]:=fWeights.Read(Weight);
 end;
 result:=fInputNorms[aLayer][Slot];
 Need(length(result)=fWidth,'attention input norm width');

end;

procedure TPasLLMInklingDecoder.ProjectAttentionRows(const aLayer:TPasLLMInt32;var aVisits:TPasLLMInklingVisits);
var Inputs:TPasLLMInklingAxes;
    Weights,Normal,Projection:TPasLLMFloatDynamicArray;
    Axis,Row,Slot,Width,Count:TPasLLMInt32;
    Visit:PPasLLMInklingVisit;
begin

 // Pack the controlled, normalized inputs for all queries, keys and values of this layer visit.
 for Axis:=0 to high(Inputs) do begin
  SetLength(Inputs[Axis],TPasLLMSizeInt(length(aVisits))*fWidth);
  Weights:=AttentionNorm(aLayer,Axis);
  for Row:=0 to length(aVisits)-1 do begin
   Visit:=@aVisits[Row];
   Normal:=Visit^.Inputs[Axis];
   if assigned(Visit^.Messages) then begin
    Normal:=Control(aLayer,Axis,Normal,Visit^.Messages[Axis]);
   end;
   Normal:=Norm(Normal,Weights,fEpsilon);
   Move(Normal[0],Inputs[Axis][TPasLLMSizeInt(Row)*fWidth],fWidth*SizeOf(TPasLLMFloat));
  end;
 end;

 // The two dynamic convolution filters are present only in full-attention layers.
 Count:=6;
 if fLocal[aLayer]=0 then begin
  Count:=8;
 end;
 for Slot:=0 to Count-1 do begin
  Projection:=fWeights.LinearRows(AttentionWeight(aLayer,Slot),Inputs[AttentionAxes[Slot]],fWidth);
  Width:=length(Projection) div length(aVisits);
  Need((Width>0) and ((length(Projection) mod length(aVisits))=0),'attention projection rows');
  for Row:=0 to length(aVisits)-1 do begin
   aVisits[Row].Projected[Slot]:=copy(Projection,TPasLLMSizeInt(Row)*Width,Width);
  end;
 end;

end;

procedure TPasLLMInklingDecoder.ProjectAttention(const aLayer,aPosition:TPasLLMInt32;const aCache:PPasLLMInklingCache;var aInputs:TPasLLMInklingAxes;
                                                 const aMessages:TPasLLMFloatDynamicArrayDynamicArray;var aVisit:TPasLLMInklingVisit;
                                                 out aQuery,aKey,aValue,aRelative,aGate,aSinks,aKeyTaps,aValueTaps,aAttended:TPasLLMFloatDynamicArray);
const AttentionCount=6;
var Projections:TPasLLMInklingProjections;
    Norms:TPasLLMInklingAxes;
    Index,Count,First:TPasLLMInt32;
    Projection:PPasLLMInklingProjection;

 procedure Bind(const aIndex:TPasLLMInt32;var aOutput:TPasLLMFloatDynamicArray);
 var Item:PPasLLMInklingProjection;
 begin
  Item:=@Projections[aIndex];
  Item^.Name:=AttentionWeight(aLayer,aIndex);
  Item^.InputIndex:=AttentionAxes[aIndex];
  Item^.Output:=@aOutput;
 end;

 function BatchProjections(const aWithControls:boolean):TPasLLMInt32;
 var GPU:TPasLLMBackendGPU;
     Context:TPasLLMGPUContext;
     Controls:TPasLLMInklingControlBatch;
     Finish:TPasLLMInklingAttentionBatch;
     Post,ExpertPost:TPasLLMInklingPostFilter;
     Router:TPasLLMInklingRouterBatch;
     Experts:TPasLLMInklingExpertBatch;
     Joined,Filtered,Routed,DeviceExperts:boolean;
     Buffers,Scales:array[0..2] of TPasLLMGPUBuffer;
     Mixed,Target:TPasLLMGPUBuffer;
     Normalize,CopyRows:TPasLLMGPUKernel;
     Item:PPasLLMInklingProjection;
     Combined:TPasLLMFloatDynamicArray;
     Slot,Batched,Total,Tiles,KeyOffset:TPasLLMInt32;
     Limit:TPasLLMInt64;
 begin

  result:=0;
  GPU:=fWeights.DeviceForLayer(Projections[0].Name);
  if not assigned(GPU) then begin
   exit;
  end;

  Context:=GPU.GPUContext;
  Context.Lock.Acquire;
  try

   // Admit the repeated NVFP4 layers before a cold attention visit can populate individual tiles.
   Experts.Banks:=nil;
   if (aLayer in [6..11,16,17]) and (aLayer>=fStart) and (aLayer<fStop) and (fPasses>1) then begin
    Experts.Banks:=fWeights.PrepareExpertBanks(Context,aLayer,fWidth,TPasJSON.GetInt64(fConfig.Properties['n_routed_experts'],128),
                                               G(aLayer)+'ffn_gate_up_exps.weight',G(aLayer)+'ffn_down_exps.weight');
   end;

   if aWithControls and (not Controls.Resolve(self,aLayer,0,length(aInputs))) then begin
    exit;
   end;

   // Keep the resident attention batch even when only some of the tap matrices fit.
   Batched:=0;
   Total:=0;
   Tiles:=0;
   Limit:=min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat));
   for Slot:=0 to Count-1 do begin

    Item:=@Projections[Slot];
    Item^.Matrix:=fWeights.CachedMatrix(Item^.Name);
    if assigned(Item^.Matrix) then begin

     if Item^.Matrix.PermutedHeads or (Item^.Matrix.Width<>fWidth) then begin
      break;
     end;
     Item^.Rows:=Item^.Matrix.Rows;
     Item^.Kernel:=Item^.Matrix.ProjectionKernel(Context);

    end else begin

     Item^.Dense:=fWeights.CachedDenseMatrix(Item^.Name,fWidth,Item^.Rows);
     if (not assigned(Item^.Dense)) or (Item^.Rows>(65535*4)) then begin
      break;
     end;
     Item^.Kernel:=Context.GetKernel('condvector',[],[]);

    end;

    if Item^.Rows>(Limit-Total) then begin
     break;
    end;
    Item^.Offset:=Total;
    inc(Total,Item^.Rows);
    inc(Batched);
    if assigned(Item^.Matrix) then begin
     inc(Tiles,length(Item^.Matrix.Tiles));
    end else begin
     inc(Tiles);
    end;

   end;

   if Batched<AttentionCount then begin
    exit;
   end;

   // A streamed tap still needs its normalized input on the host.
   KeyOffset:=Total;
   if aWithControls and (Batched<Count) then begin
    if fWidth>((Limit-Total) div 2) then begin
     exit;
    end;
    inc(Total,2*fWidth);
   end;

   Joined:=(Batched=Count) and Finish.Resolve(self,Context,aLayer,aPosition,Total,aCache,Projections);
   Filtered:=Joined and Post.Resolve(self,Context,aLayer,2,Finish.Rows,aCache);
   Routed:=Filtered and Router.PrepareResidual(self,Context,aLayer,aVisit);
   DeviceExperts:=Routed and Experts.Resolve(self,Context,aLayer,Router.Rows) and ExpertPost.Resolve(self,Context,aLayer,3,fWidth,aVisit.Cache);
   if Routed then begin
    SetLength(Combined,(2*fWidth)+Router.Rows);
   end else if Joined then begin
    SetLength(Combined,Finish.Rows);
   end else begin
    SetLength(Combined,Total);
   end;
   if aWithControls then begin

    // Keep controller outputs on the device for the resident projections.
    Mixed:=fWeights.Scratch(Context,6,3*fWidth,true);
    if not assigned(Mixed) then begin
     exit;
    end;
    for Slot:=0 to high(Buffers) do begin
     Buffers[Slot]:=fWeights.Scratch(Context,3+Slot,fWidth,true);
     Scales[Slot]:=fWeights.StateBuffer(Context,Norms[Slot],false);
     if (not assigned(Buffers[Slot])) or (not assigned(Scales[Slot])) then begin
      exit;
     end;
    end;

    Controls.Upload(fWeights,Context,aInputs,aMessages,Combined);
    Normalize:=Context.GetKernel('rmsnorm',[],[]);
    if Total>KeyOffset then begin
     CopyRows:=Context.GetKernel('copy',[],[]);
    end;
    inc(Tiles,3*Controls.Count);

   end else begin

    fWeights.PrepareVectors(Context,aInputs[0],Combined);
    Buffers[0]:=fWeights.VectorInput;
    Buffers[1]:=fWeights.UploadVector(Context,1,aInputs[1]);
    Buffers[2]:=fWeights.UploadVector(Context,2,aInputs[2]);

   end;

   if Joined then begin
    Target:=Finish.Projected;
   end else begin
    Target:=fWeights.VectorOutput;
   end;

   GPU.BeginKernelBatch;
   try

    if aWithControls then begin
     Controls.RecordControls(GPU,Mixed);
     // All three weighted norms read from disjoint spans and write to separate buffers.
     for Slot:=0 to high(Buffers) do begin
      GPU.RecordKernel(Normalize,[Mixed,Scales[Slot],Buffers[Slot]],
                       ['count','rows','xOffset','xCount1','xCount2','yCount1','yCount2','epsilon'],
                       [fWidth,1,Slot*fWidth,1,1,1,1,PPasLLMUInt32(@fEpsilon)^],1,1,1,Slot=high(Buffers));
     end;
    end;

    // The projections have independent outputs. One barrier covers all their writes.
    for Slot:=0 to Batched-1 do begin
     Item:=@Projections[Slot];
     if assigned(Item^.Matrix) then begin
      Item^.Matrix.RecordProjection(GPU,Item^.Kernel,Buffers[Item^.InputIndex],Target,Item^.Offset,Slot=(Batched-1));
     end else begin
      GPU.RecordKernel(Item^.Kernel,[Buffers[Item^.InputIndex],Item^.Dense,Target],
                       ['depth','count','branches','target0','floatWeights'],
                       [fWidth,Item^.Rows,1,Item^.Offset,1],(Item^.Rows+3) div 4,1,1,Slot=(Batched-1));
     end;
    end;

    if Joined then begin
     Finish.RecordAttention(self,GPU,aPosition,Projections);
     if Filtered then begin
      Post.RecordFilter(GPU,fWeights.VectorOutput,aPosition);
     end;
     if Routed then begin
      Router.RecordResidual(GPU,fWeights.VectorOutput);
      if DeviceExperts then begin
       Experts.RecordExperts(GPU,fWeights.VectorOutput);
       ExpertPost.RecordFilter(GPU,fWeights.VectorOutput,aVisit.Position);
      end;
     end;
    end else if Total>KeyOffset then begin
     for Slot:=1 to 2 do begin
      GPU.RecordKernel(CopyRows,[Buffers[Slot],fWeights.VectorOutput],
                       ['count','rows','aCount1','aCount2','yOffset','yCount1','yCount2'],
                       [fWidth,1,1,1,KeyOffset+((Slot-1)*fWidth),1,1],(fWidth+255) div 256,1,1,Slot=2);
     end;
    end;

   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);

   // Commit completed cache writes before reading back the projection or the routed residual.
   if Joined then begin
    aVisit.Filtered[2]:=Filtered;
    Finish.FinishGrowth(fWeights,aCache,true);
   end;
   Context.ReadBuffer(fWeights.VectorOutput,0,pointer(Combined),length(Combined)*SizeOf(TPasLLMFloat));
   if Joined then begin
    if Routed then begin
     if DeviceExperts then begin
      aVisit.ExpertOutput:=copy(Combined,0,fWidth);
      aVisit.Filtered[3]:=true;
      inc(Tiles,Experts.Top*2);
      fWeights.CountExpertBankBatch;
     end else begin
      aVisit.Normal:=copy(Combined,0,fWidth);
      aVisit.Scores:=copy(Combined,fWidth,Router.Rows);
     end;
     aAttended:=copy(Combined,fWidth+Router.Rows,fWidth);
     inc(Tiles,Router.Tiles);
    end else begin
     aAttended:=Combined;
    end;
    if assigned(Finish.Matrix) then begin
     inc(Tiles,length(Finish.Matrix.Tiles));
    end else begin
     inc(Tiles);
    end;
    fWeights.CountResident(Tiles);
    result:=Batched;
    exit;
   end;
   for Slot:=0 to Batched-1 do begin
    Item:=@Projections[Slot];
    Item^.Output^:=copy(Combined,Item^.Offset,Item^.Rows);
   end;
   if Total>KeyOffset then begin
    aInputs[1]:=copy(Combined,KeyOffset,fWidth);
    aInputs[2]:=copy(Combined,KeyOffset+fWidth,fWidth);
   end;
   fWeights.CountResident(Tiles);
   result:=Batched;

  finally
   Finish.FinishGrowth(fWeights,aCache,false);
   Context.Lock.Release;
  end;

 end;

begin

 aAttended:=nil;
 Bind(0,aQuery);
 Bind(1,aKey);
 Bind(2,aValue);
 Bind(3,aRelative);
 Bind(4,aGate);
 Bind(5,aSinks);
 Count:=AttentionCount;
 if fLocal[aLayer]=0 then begin
  Bind(6,aKeyTaps);
  Bind(7,aValueTaps);
  Count:=length(Projections);
 end else begin
  Projections[6].Offset:=0;
  Projections[7].Offset:=0;
 end;

 // Share each resolved scale between the device and host paths.
 for Index:=0 to high(aInputs) do begin
  Norms[Index]:=AttentionNorm(aLayer,Index);
  Need(length(aInputs[Index])=fWidth,'attention input norm width');
 end;

 First:=0;
 if length(aMessages)>0 then begin
  First:=BatchProjections(true);
  if (First=0) and (not TryDeviceControls(aLayer,0,aInputs,aMessages,aInputs)) then begin
   for Index:=0 to high(aInputs) do begin
    aInputs[Index]:=Control(aLayer,Index,aInputs[Index],aMessages[Index]);
   end;
  end;
 end;

 if First=0 then begin
  for Index:=0 to high(aInputs) do begin
   aInputs[Index]:=Norm(aInputs[Index],Norms[Index],fEpsilon);
  end;
  First:=BatchProjections(false);
 end;

 // Individual projections also load cold weights and respect CPU placement or a bounded cache.
 for Index:=First to Count-1 do begin
  Projection:=@Projections[Index];
  Projection^.Output^:=fWeights.Linear(Projection^.Name,aInputs[Projection^.InputIndex]);
 end;

end;

type TPasLLMInklingHeads=record
      Query:PPasLLMFloatArray;
      RelativeQuery:PPasLLMFloatArray;
      Profiles:PPasLLMFloatArray;
      Sinks:PPasLLMFloatArray;
      Gate:PPasLLMFloatArray;
      Output:PPasLLMFloatArray;
      Cache:PPasLLMInklingCache;
      Capacity:TPasLLMInt32;
      GroupSize:TPasLLMInt32;
      Width:TPasLLMInt32;
      KVWidth:TPasLLMInt32;
      Relative:TPasLLMInt32;
      Extent:TPasLLMInt32;
      First:TPasLLMInt32;
      Last:TPasLLMInt32;
      GGUF:boolean;
     end;
     PPasLLMInklingHeads=^TPasLLMInklingHeads;

// Each worker has its own double precision value accumulators and scores including one denominator-only sink.
procedure InklingHeads(const aJob:PPasMPJob;const aThreadIndex:TPasMPInt32;const aData:pointer;
                       const aFromIndex,aToIndex:TPasMPNativeInt);
type TPasLLMInklingValueSums=array of TPasLLMDouble;
var Job:PPasLLMInklingHeads;
    Scores:TPasLLMFloatDynamicArray;
    Sums:TPasLLMInklingValueSums;
    Head,Position,Column,Count,Lag,Index,Base,Offset,Row:TPasLLMSizeInt;
    Sum,Total:TPasLLMDouble;
    Highest,Weight:TPasLLMFloat;
begin

 Job:=aData;
 Count:=(Job^.Last-Job^.First)+1;
 SetLength(Scores,Count+1);
 SetLength(Sums,Job^.Width);
 for Head:=aFromIndex to aToIndex do begin

  // Nearby keys also contribute the profile at their lag in the layout of the checkpoint.
  Base:=Head*Job^.Width;
  Offset:=(Head div Job^.GroupSize)*Job^.Width;
  Scores[Count]:=Job^.Sinks^[Head];
  Highest:=Scores[Count];
  for Position:=Job^.First to Job^.Last do begin
   Row:=((Position mod Job^.Capacity)*Job^.KVWidth)+Offset;
   Sum:=0.0;
   for Column:=0 to Job^.Width-1 do begin
    Sum:=Sum+(Job^.Query^[Base+Column]*Job^.Cache^.Keys[Row+Column]);
   end;
   Sum:=Sum/sqrt(Job^.Width);
   Lag:=Job^.Last-Position;
   if Lag<Job^.Extent then begin
    for Column:=0 to Job^.Relative-1 do begin
     if Job^.GGUF then begin
      Index:=(Lag*Job^.Relative)+Column;
     end else begin
      Index:=(Column*Job^.Extent)+Lag;
     end;
     Sum:=Sum+(Job^.RelativeQuery^[(Head*Job^.Relative)+Column]*Job^.Profiles^[Index]);
    end;
   end;
   Scores[Position-Job^.First]:=Sum;
   Highest:=max(Highest,Scores[Position-Job^.First]);
  end;

  // The key and value rings share their wrap point. Each value row is contiguous.
  PasLLMTransform(pointer(Scores),Count+1,TPasLLMTransform.ShiftedExp,Highest);
  Total:=Scores[Count];
  FillChar(Sums[0],Job^.Width*SizeOf(TPasLLMDouble),0);
  for Position:=Job^.First to Job^.Last do begin
   Row:=((Position mod Job^.Capacity)*Job^.KVWidth)+Offset;
   Weight:=Scores[Position-Job^.First];
   Total:=Total+Weight;
   for Column:=0 to Job^.Width-1 do begin
    Sums[Column]:=Sums[Column]+(Weight*Job^.Cache^.Values[Row+Column]);
   end;
  end;

  // Only this worker writes the completed head.
  for Column:=0 to Job^.Width-1 do begin
   Job^.Output^[Base+Column]:=(Sums[Column]/Total)*Job^.Gate^[Base+Column];
  end;

 end;

end;

function TPasLLMInklingDecoder.Attention(const aLayer,aPosition:TPasLLMInt32;const aCache:PPasLLMInklingCache;
                                         var aInputs:TPasLLMInklingAxes;const aMessages:TPasLLMFloatDynamicArrayDynamicArray;
                                         var aVisit:TPasLLMInklingVisit):TPasLLMFloatDynamicArray;
var Q,K,V,R,Gate,Sinks,KeyTaps,ValueTaps,Profiles,Attended:TPasLLMFloatDynamicArray;
    Pool:TPasMP;
    Job:TPasLLMInklingHeads;
    HP,GP:string;
    Heads,KVHeads,Dim,KVWidth,Relative,Extent,FloorPos,Start,Capacity,Slot,Head,Column:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Energy,Factor:TPasLLMDouble;
    Tau,Threshold:TPasLLMFloat;

 function TryDeviceAttention(const aOutputName:string;out aOutput:TPasLLMFloatDynamicArray):boolean;
 var GPU:TPasLLMBackendGPU;
     Context:TPasLLMGPUContext;
     Batch:TPasLLMInklingAttentionBatch;
     CopyRows:TPasLLMGPUKernel;
     Inputs:TPasLLMFloatDynamicArray;
     Offset,KeyOffset:TPasLLMInt32;
     Limit,InputFloats:TPasLLMInt64;

  procedure Append(const aData:TPasLLMFloatDynamicArray);
  begin
   Move(aData[0],Inputs[Offset],length(aData)*SizeOf(TPasLLMFloat));
   inc(Offset,length(aData));
  end;

  procedure WriteRow(const aBuffer:TPasLLMGPUBuffer;const aOffset:TPasLLMInt32);
  begin
   GPU.RecordKernel(CopyRows,[fWeights.VectorInput,aBuffer],
                    ['rows','count','aCount1','aCount2','yCount1','yCount2','aOffset','yOffset'],
                    [1,KVWidth,1,1,1,1,aOffset,Slot*KVWidth],min(65535,1+((KVWidth-1) div 256)));
  end;

 begin

  result:=false;
  GPU:=fWeights.DeviceForLayer(aOutputName);
  if not assigned(GPU) then begin
   exit;
  end;

  // Bound scratch sizes and dispatch dimensions before narrowing to the shader's indices.
  Limit:=min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat));
  InputFloats:=(((TPasLLMInt64(length(Q))*2)+length(R))+Heads)+(TPasLLMInt64(KVWidth)*2);
  if InputFloats>Limit then begin
   exit;
  end;

  Batch.Heads:=Heads;
  Batch.KVHeads:=KVHeads;
  Batch.Width:=Dim;
  Batch.Relative:=Relative;
  Batch.Extent:=Extent;
  Batch.First:=Start;
  Batch.Visible:=(aPosition-Start)+1;

  Context:=GPU.GPUContext;
  Context.Lock.Acquire;
  try

   if not Batch.ResolveOutput(self,Context,aOutputName,aLayer,aPosition,0,aCache) then begin
    exit;
   end;

   // Pack all per-token inputs once. Both cache appends read their rows from the same upload.
   SetLength(Inputs,InputFloats);
   Offset:=0;
   Append(Q);
   Append(R);
   Append(Gate);
   Append(Sinks);
   KeyOffset:=Offset;
   Append(K);
   Append(V);

   SetLength(aOutput,Batch.Rows);
   fWeights.PrepareVectors(Context,Inputs,aOutput);
   CopyRows:=Context.GetKernel('copy',[],[]);

   GPU.BeginKernelBatch;
   try
    WriteRow(Batch.Keys,KeyOffset);
    WriteRow(Batch.Values,KeyOffset+KVWidth);
    Batch.RecordOutput(fWeights,GPU,fWeights.VectorInput,0);
   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);

   Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aOutput),length(aOutput)*SizeOf(TPasLLMFloat));
   if assigned(Batch.Matrix) then begin
    fWeights.CountResident(length(Batch.Matrix.Tiles));
   end else begin
    fWeights.CountResident(1);
   end;
   result:=true;

  finally
   Context.Lock.Release;
  end;

 end;

begin

 HP:=H(aLayer)+'attn.';
 GP:=G(aLayer);
 if length(fProfiles[aLayer])=0 then begin
  fProfiles[aLayer]:=fWeights.Read(Name(HP+'rel_logits_proj.proj',GP+'attn_rel_bias.weight'));
 end;
 Profiles:=fProfiles[aLayer];

 if assigned(aVisit.Projected[0]) then begin
  Q:=aVisit.Projected[0];
  K:=aVisit.Projected[1];
  V:=aVisit.Projected[2];
  R:=aVisit.Projected[3];
  Gate:=aVisit.Projected[4];
  Sinks:=aVisit.Projected[5];
  KeyTaps:=aVisit.Projected[6];
  ValueTaps:=aVisit.Projected[7];
 end else begin
  ProjectAttention(aLayer,aPosition,aCache,aInputs,aMessages,aVisit,Q,K,V,R,Gate,Sinks,KeyTaps,ValueTaps,result);
  if assigned(result) then begin
   exit;
  end;
 end;

 // Restore device-owned rows before an ordinary visit appends to the host history.
 if aCache^.DeviceAttention then begin
  fWeights.ReleaseState(aCache^.History[0],true);
  fWeights.ReleaseState(aCache^.History[1],true);
  fWeights.ReleaseState(aCache^.Keys,true);
  fWeights.ReleaseState(aCache^.Values,true);
  aCache^.DeviceAttention:=false;
 end;

 Heads:=length(Sinks);
 Need((Heads>0) and (length(Q)>=Heads) and ((length(Q) mod Heads)=0),'query heads');
 Dim:=length(Q) div Heads;
 KVWidth:=length(K);
 KVHeads:=KVWidth div Dim;
 Relative:=length(R) div Heads;
 Need((Relative>0) and (KVHeads>0) and ((Heads mod KVHeads)=0) and (KVWidth=(KVHeads*Dim)) and
      (length(V)=KVWidth) and (length(Gate)=length(Q)) and (length(R)=(Heads*Relative)),'attention projections');
 Extent:=length(Profiles) div Relative;
 Need((Extent>0) and (length(Profiles)=(Extent*Relative)),'relative position profiles');

 // Full attention predicts additional convolution taps for each key/value head at this position.
 Tau:=1.0;
 Start:=0;
 K:=Convolve(aLayer,aPosition,0,KVHeads,aCache,K,KeyTaps);
 V:=Convolve(aLayer,aPosition,1,KVHeads,aCache,V,ValueTaps);
 if fLocal[aLayer]=0 then begin
  FloorPos:=TPasJSON.GetInt64(fConfig.Properties['log_scaling_n_floor'],8192);
  Need(FloorPos>0,'log scaling floor');
  Tau:=1.0+(TPasJSON.GetNumber(fConfig.Properties['log_scaling_alpha'],0.1)*
            ln(max(1.0,TPasLLMDouble(aPosition+1)/FloorPos)));
 end else begin
  Start:=max(0,(aPosition+1)-fWindow);
 end;

 Threshold:=TPasJSON.GetNumber(fConfig.Properties['qk_l2_clip_threshold'],2.0*sqrt(Dim));
 Clip(Q,ReadNorm(Name(HP+'q_l2_clip.scale',GP+'attn_q_clip.weight')),Dim,Threshold,Tau);
 Clip(K,nil,Dim,Threshold,1.0);
 Clip(R,ReadNorm(Name(HP+'rel_l2_clip.scale',GP+'attn_rel_clip.weight')),Relative,
      TPasJSON.GetNumber(fConfig.Properties['rel_l2_clip_threshold'],8.0),Tau);
 for Head:=0 to KVHeads-1 do begin
  Energy:=0.0;
  for Column:=0 to Dim-1 do begin
   Energy:=Energy+sqr(TPasLLMDouble(V[(Head*Dim)+Column]));
  end;
  Factor:=1.0/sqrt((Energy/Dim)+fEpsilon);
  for Column:=0 to Dim-1 do begin
   Index:=(TPasLLMSizeInt(Head)*Dim)+Column;
   V[Index]:=V[Index]*Factor;
  end;
 end;

 // Grow each visit's cache geometrically. Sliding layers roll over only after reaching the window.
 Capacity:=AttentionCapacity(aLayer,aPosition,KVWidth,aCache);
 ResizeHostCache(TPasLLMSizeInt(Capacity)*KVWidth,aCache);
 Slot:=aPosition mod Capacity;
 Move(K[0],aCache^.Keys[TPasLLMSizeInt(Slot)*KVWidth],KVWidth*SizeOf(TPasLLMFloat));
 Move(V[0],aCache^.Values[TPasLLMSizeInt(Slot)*KVWidth],KVWidth*SizeOf(TPasLLMFloat));

 if TryDeviceAttention(Name(HP+'wo_ud.weight',GP+'attn_output.weight'),result) then begin
  exit;
 end;

 // A later device visit must upload the rows added while this visit ran on the host.
 fWeights.ReleaseState(aCache^.Keys);
 fWeights.ReleaseState(aCache^.Values);

 // Prepare the shared projections before distributing the independent heads.
 SetLength(Attended,length(Q));
 fWeights.Activate(pointer(Gate),length(Gate),TPasLLMActivation.Sigmoid);
 Job.Query:=pointer(Q);
 Job.RelativeQuery:=pointer(R);
 Job.Profiles:=pointer(Profiles);
 Job.Sinks:=pointer(Sinks);
 Job.Gate:=pointer(Gate);
 Job.Output:=pointer(Attended);
 Job.Cache:=aCache;
 Job.Capacity:=Capacity;
 Job.GroupSize:=Heads div KVHeads;
 Job.Width:=Dim;
 Job.KVWidth:=KVWidth;
 Job.Relative:=Relative;
 Job.Extent:=Extent;
 Job.First:=Start;
 Job.Last:=aPosition;
 Job.GGUF:=fWeights.GGUF;

 // Short contexts stay on the calling thread.
 Pool:=fWeights.HostPool;
 if assigned(Pool) and (Heads>1) and ((TPasLLMInt64(length(Q))*((aPosition-Start)+1))>=65536) then begin
  {$if declared(PasMPStaticRanges)}
  Pool.ParallelForStatic(@Job,0,Heads-1,InklingHeads);
  {$else}
  Pool.Invoke(Pool.ParallelFor(@Job,0,Heads-1,InklingHeads,1,PasMPDefaultDepth,nil,0,0,0,false));
  {$ifend}
 end else begin
  InklingHeads(nil,0,@Job,0,Heads-1);
 end;
 result:=fWeights.Linear(Name(HP+'wo_ud.weight',GP+'attn_output.weight'),Attended);

end;

// Dequantize the logical FP32 rows requested by the placement and expert cache.
function TPasLLMInklingDecoder.DecodeExpertTile(const aName:string;const aFirst,aCount:Int64):TPasLLMFloatDynamicArray;
var Dimensions,ScaleDimensions:TPasLLMSafeTensorsShape;
    Encoded,Scales,Extra:TPasLLMFloatDynamicArray;
    Width,Rows,Row,Stride,GroupSize,Group,Lane,Index,Expert,Code,Exponent,Divisor:TPasLLMInt32;
    FirstRow:Int64;
    Outer,BlockScale,Value:TPasLLMFloat;
    NVFP4:boolean;
begin

 Dimensions:=fWeights.Shape(aName);
 ScaleDimensions:=fWeights.Shape(aName+'_scale');
 Need((length(Dimensions)=3) and (length(ScaleDimensions)=3),'expert rank');
 NVFP4:=fWeights.Has(aName+'_amax');
 if NVFP4 then begin
  GroupSize:=16;
  Divisor:=2;
 end else begin
  GroupSize:=32;
  Divisor:=1;
 end;

 Need((Dimensions[1]>0) and (Dimensions[1]<=high(TPasLLMInt32)) and (Dimensions[2]>0) and
      (Dimensions[2]<=(high(TPasLLMInt32) div Divisor)),'expert dimensions');
 Stride:=Dimensions[2];
 Width:=Stride*Divisor;
 Need(((Width mod GroupSize)=0) and (ScaleDimensions[0]=Dimensions[0]) and (ScaleDimensions[1]=Dimensions[1]) and
      (ScaleDimensions[2]=(Width div GroupSize)),'expert scale dimensions');
 Need((aFirst>=0) and ((aFirst mod Width)=0) and (aCount>0) and (aCount<=(high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) and
      ((aCount mod Width)=0),'expert tile alignment');
 FirstRow:=aFirst div Width;
 Rows:=aCount div Width;
 Expert:=FirstRow div Dimensions[1];
 Need((Expert>=0) and (Expert<Dimensions[0]) and (((FirstRow mod Dimensions[1])+Rows)<=Dimensions[1]),'expert tile range');

 Outer:=1.0;
 if NVFP4 then begin
  Extra:=fWeights.Read(aName+'_outer_scale_denominator');
  Need((length(Extra)=1) and (Extra[0]>0.0),'NVFP4 denominator');
  Outer:=fWeights.Slice(aName+'_amax',Expert,1)[0]/Extra[0];
 end;
 Encoded:=fWeights.Slice(aName,aFirst div Divisor,aCount div Divisor);
 Scales:=fWeights.Slice(aName+'_scale',aFirst div GroupSize,aCount div GroupSize);
 result:=nil;
 SetLength(result,aCount);

 // Each NVFP4 block packs adjacent columns into E2M1 nibbles. MXFP8 stores E4M3 and a biased exponent.
 for Row:=0 to Rows-1 do begin
  for Group:=0 to (Width div GroupSize)-1 do begin
   BlockScale:=Scales[(Row*(Width div GroupSize))+Group];
   if NVFP4 then begin
    BlockScale:=BlockScale*Outer;
   end else begin
    Exponent:=trunc(BlockScale);
    Need((Exponent>=0) and (Exponent<255),'MXFP8 scale');
    BlockScale:=ldexp(1.0,Exponent-127);
   end;

   for Lane:=0 to GroupSize-1 do begin
    Index:=(Row*Width)+((Group*GroupSize)+Lane);
    if NVFP4 then begin
     Code:=(trunc(Encoded[Index div 2]) shr ((Lane and 1)*4)) and 15;
     Value:=E2M1[Code and 7];
     if (Code and 8)<>0 then begin
      Value:=-Value;
     end;
    end else begin
     Value:=Encoded[Index];
    end;
    result[Index]:=Value*BlockScale;
   end;

  end;
 end;

end;

function TPasLLMInklingDecoder.Expert(const aLayer,aExpert:TPasLLMInt32;const aGate:boolean;
                                      const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Matrix,ScaleName:string;
    Encoded,Scale:TPasLLMFloatDynamicArray;
    Dimensions:TPasLLMSafeTensorsShape;
    Rows,Row,Index:TPasLLMInt32;
begin

 if aGate then begin
  Matrix:=Name(H(aLayer)+'mlp.experts.w13_weight',G(aLayer)+'ffn_gate_up_exps.weight');
 end else begin
  Matrix:=Name(H(aLayer)+'mlp.experts.w2_weight',G(aLayer)+'ffn_down_exps.weight');
 end;
 if fWeights.GGUF then begin
  result:=fWeights.Linear(Matrix,aInput,aExpert);
  ScaleName:=copy(Matrix,1,length(Matrix)-length('weight'))+'scale';
  if fWeights.Has(ScaleName) then begin
   Scale:=fWeights.Slice(ScaleName,aExpert,1);
   for Index:=0 to length(result)-1 do begin
    result[Index]:=result[Index]*Scale[0];
   end;
  end;
  exit;
 end;

 if fWeights.Has(Matrix+'_scale') then begin
  Dimensions:=fWeights.Shape(Matrix);
  Need((length(Dimensions)=3) and (Dimensions[1]>0) and (Dimensions[1]<=high(TPasLLMInt32)) and
       (aExpert>=0) and (aExpert<Dimensions[0]),'expert dimensions');
  if fWeights.Has(Matrix+'_amax') then begin
   Need(Dimensions[2]*2=length(aInput),'NVFP4 input width');
  end else begin
   Need(Dimensions[2]=length(aInput),'MXFP8 input width');
  end;
  Encoded:=fWeights.LinearDecodedExpert(Matrix,aInput,aExpert,Dimensions[1],DecodeExpertTile);
 end else begin
  Encoded:=fWeights.Linear(Matrix,aInput,aExpert);
 end;
 if not aGate then begin
  result:=Encoded;
  exit;
 end;

 // The HF gate/up rows are interleaved before the softcapped SwiGLU.
 Rows:=length(Encoded);
 Need((Rows mod 2)=0,'expert gate rows');
 result:=nil;
 SetLength(result,Rows);
 for Row:=0 to (Rows div 2)-1 do begin
  result[Row]:=Encoded[Row*2];
  result[(Rows div 2)+Row]:=Encoded[(Row*2)+1];
 end;

end;

// Keep the activations and expert branches on the device until the mixture is complete.
function TPasLLMInklingDecoder.TryRoutedExperts(const aLayer:TPasLLMInt32;const aExperts:TPasLLMInt32DynamicArray;
                                                const aInput,aChosen:TPasLLMFloatDynamicArray;const aFactor:TPasLLMDouble;
                                                const aGateCap,aUpCap:TPasLLMFloat;var aVisit:TPasLLMInklingVisit;out aOutput:TPasLLMFloatDynamicArray):boolean;
type TPasLLMInklingExpertMatrices=array of TPasLLMPackedMatrix;
var GPU:TPasLLMBackendGPU;
    Post:TPasLLMInklingPostFilter;
    Filtered:boolean;
    Context:TPasLLMGPUContext;
    Raw,Branches:TPasLLMGPUBuffer;
    Project,DownProject,Activate,Mix:TPasLLMGPUKernel;
    Gates,Downs:TPasLLMInklingExpertMatrices;
    Gate,Down:TPasLLMPackedMatrix;
    Input,GateScales,DownScales:TPasLLMFloatDynamicArray;
    Prefix,GateName,DownName,Suffix:string;
    Rank,Index,Count,Inner,Offset,Tiles:TPasLLMInt32;
    First,GroupSize:TPasLLMInt32;
    MaxFloats:TPasLLMInt64;

 // Pair adjacent ranks when their weight tiles match. A trailing rank uses its original kernel.
 procedure ProjectGroup(const aMatrices:TPasLLMInklingExpertMatrices;const aSingle:TPasLLMGPUKernel;
                        const aSource,aTarget:TPasLLMGPUBuffer;const aOffset,aInputStride:TPasLLMInt32);
 var Slot,TargetOffset,InputOffset:TPasLLMInt32;
     Matrix:TPasLLMPackedMatrix;
     PairKernel:TPasLLMGPUKernel;
 begin

  if GroupSize=1 then begin
   aMatrices[First].RecordProjection(GPU,aSingle,aSource,aTarget,aOffset);
   exit;
  end;
  PairKernel:=Context.GetKernel('ggufpair',['slicedInput'],[ord(aInputStride<>0)]);

  // Both projections read the same input for gate/up and separate slices for down.
  Slot:=0;
  while Slot<GroupSize do begin
   Matrix:=aMatrices[First+Slot];
   TargetOffset:=aOffset+(Slot*Matrix.Rows);
   InputOffset:=Slot*aInputStride;

   if ((Slot+1)<GroupSize) and
      Matrix.TryRecordProjectionPair(aMatrices[(First+Slot)+1],GPU,PairKernel,aSource,aTarget,TargetOffset,InputOffset,aInputStride,
                                     Slot=(GroupSize-2)) then begin
    inc(Slot,2);
   end else begin
    Matrix.RecordProjection(GPU,aSingle,aSource,aTarget,TargetOffset,Slot=(GroupSize-1),InputOffset);
    inc(Slot);
   end;
  end;

 end;
begin

 result:=false;
 if not fWeights.GGUF then begin
  exit;
 end;

 Prefix:=G(aLayer);
 GPU:=fWeights.DeviceForLayer(Prefix);
 if not assigned(GPU) then begin
  exit;
 end;

 // The branch buffer and the input followed by three coefficients per expert use 32-bit shader indices.
 Count:=length(aExperts);
 MaxFloats:=min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat));
 if (Count=0) or ((TPasLLMInt64(Count)*fWidth)>MaxFloats) or ((fWidth+(TPasLLMInt64(Count)*3))>MaxFloats) then begin
  exit;
 end;

 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try

  // A cold or streamed expert takes the existing projection path, which also populates the device cache.
  GateName:=Prefix+'ffn_gate_up_exps.';
  DownName:=Prefix+'ffn_down_exps.';
  SetLength(Gates,Count);
  SetLength(Downs,Count);
  Inner:=0;
  Tiles:=0;

  for Rank:=0 to Count-1 do begin
   Suffix:='weight#'+IntToStr(aExperts[Rank]);
   Gate:=fWeights.CachedMatrix(GateName+Suffix);
   Down:=fWeights.CachedMatrix(DownName+Suffix);
   if (not assigned(Gate)) or (not assigned(Down)) then begin
    exit;
   end;
   Gates[Rank]:=Gate;
   Downs[Rank]:=Down;

   if Rank=0 then begin
    Inner:=Down.Width;
    if (TPasLLMInt64(Inner)*2)>MaxFloats then begin
     exit;
    end;
   end;

   if (Gate.Width<>fWidth) or (Gate.Rows<>(TPasLLMInt64(Inner)*2)) or
      (Down.Width<>Inner) or (Down.Rows<>fWidth) then begin
    exit;
   end;
   inc(Tiles,length(Gate.Tiles)+length(Down.Tiles));
  end;

  // Collect just the selected scales and routing weights after the shared input vector.
  if fWeights.Has(GateName+'scale') then begin
   GateScales:=fWeights.Read(GateName+'scale');
  end;
  if fWeights.Has(DownName+'scale') then begin
   DownScales:=fWeights.Read(DownName+'scale');
  end;

  SetLength(Input,fWidth+(Count*3));
  Move(aInput[0],Input[0],fWidth*SizeOf(TPasLLMFloat));

  for Rank:=0 to Count-1 do begin
   Offset:=fWidth+(Rank*3);
   Index:=aExperts[Rank];
   Input[Offset]:=1.0;
   Input[Offset+1]:=1.0;

   if assigned(GateScales) then begin
    Need(Index<length(GateScales),'expert gate scale');
    Input[Offset]:=GateScales[Index];
   end;
   if assigned(DownScales) then begin
    Need(Index<length(DownScales),'expert down scale');
    Input[Offset+1]:=DownScales[Index];
   end;

   Input[Offset+2]:=aChosen[Rank]*aFactor;
  end;

  // Give each rank its own gate/up slice when the larger workspace fits.
  SetLength(aOutput,fWidth);
  fWeights.PrepareVectors(Context,Input,aOutput);
  Branches:=fWeights.Scratch(Context,2,Count*fWidth);
  Project:=Context.GetKernel('ggufvector',[],[]);
  DownProject:=Project;
  GroupSize:=1;
  if (Count>1) and (Count<=65535) and ((Inner mod 4)=0) and ((TPasLLMInt64(Count)*Inner*2)<=MaxFloats) then begin
   Raw:=fWeights.Scratch(Context,0,Count*Inner*2,true);
   if assigned(Raw) then begin
    GroupSize:=Count;
    DownProject:=Context.GetKernel('ggufvector',['slicedInput'],[1]);
   end;
  end;

  // Under memory pressure, reuse a single expert's gate/up slice.
  if GroupSize=1 then begin
   Raw:=fWeights.Scratch(Context,0,Inner*2);
  end;

  Activate:=Context.GetKernel('inklingexpert',[],[]);
  Mix:=Context.GetKernel('inklingexpert',['mixExperts'],[1]);
  Filtered:=Post.Resolve(self,Context,aLayer,3,fWidth,aVisit.Cache);

  GPU.BeginKernelBatch;
  try

   First:=0;
   while First<Count do begin

    // Independent gate/up projections share the barrier before the activation.
    ProjectGroup(Gates,Project,fWeights.VectorInput,Raw,0,0);

    // Replace each gate with its activation after reading the paired up value.
    GPU.RecordKernel(Activate,[Raw,fWeights.VectorInput,Raw],['width','parameterOffset','gateCap','upCap'],
                     [Inner,fWidth+(First*3),PPasLLMUInt32(@aGateCap)^,PPasLLMUInt32(@aUpCap)^],
                     min(65535,1+((Inner-1) div 256)),GroupSize);

    // Each down projection reads its own slice and writes its original rank in the mixture.
    ProjectGroup(Downs,DownProject,Raw,Branches,First*fWidth,Inner*2);

    inc(First,GroupSize);
   end;

   GPU.RecordKernel(Mix,[Branches,fWeights.VectorInput,fWeights.VectorOutput],['width','parameterOffset','experts'],
                    [fWidth,fWidth,Count],min(65535,1+((fWidth-1) div 256)));
   if Filtered then begin
    Post.RecordFilter(GPU,fWeights.VectorOutput,aVisit.Position);
   end;

  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

  Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aOutput),length(aOutput)*SizeOf(TPasLLMFloat));
  aVisit.Filtered[3]:=Filtered;
  fWeights.CountResident(Tiles);
  result:=true;

 finally
  Context.Lock.Release;
 end;

end;

// Resolve the router before any part of the attention or controller batch is recorded.
function TPasLLMInklingRouterBatch.Resolve(const aDecoder:TPasLLMInklingDecoder;const aContext:TPasLLMGPUContext;const aLayer:TPasLLMInt32;
                                           const aName:string;const aControlled:boolean):boolean;
begin

 result:=false;
 Width:=aDecoder.fWidth;
 Epsilon:=aDecoder.fEpsilon;
 Controlled:=aControlled;
 if Controlled and (not Controls.Resolve(aDecoder,aLayer,3,1)) then begin
  exit;
 end;

 // Both packed and dense projections use the normalized prefix of the readback buffer.
 Matrix:=aDecoder.fWeights.CachedMatrix(aName);
 if assigned(Matrix) then begin
  if Matrix.PermutedHeads or (Matrix.Width<>Width) then begin
   exit;
  end;
  Rows:=Matrix.Rows;
  Tiles:=length(Matrix.Tiles);
  Project:=Matrix.ProjectionKernel(aContext);
 end else begin
  Dense:=aDecoder.fWeights.CachedDenseMatrix(aName,Width,Rows);
  if (not assigned(Dense)) or (Rows>(65535*4)) then begin
   exit;
  end;
  Tiles:=1;
  Project:=aContext.GetKernel('condvector',[],[]);
 end;
 if (TPasLLMInt64(Width)+Rows)>min(TPasLLMInt64(high(TPasLLMInt32)),high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) then begin
  exit;
 end;

 Scales:=aDecoder.fWeights.StateBuffer(aContext,aDecoder.fMLPNorms[aLayer],false);
 if not assigned(Scales) then begin
  exit;
 end;
 if Controlled then begin
  Normalize:=aContext.GetKernel('rmsnorm',[],[]);
  inc(Tiles,3);
 end else begin
  Normalize:=aContext.GetKernel('inklingresidual',['operation'],[3]);
 end;
 result:=true;

end;

procedure TPasLLMInklingRouterBatch.RecordRouter(const aGPU:TPasLLMBackendGPU;const aInput,aOutput:TPasLLMGPUBuffer);
var Source:TPasLLMGPUBuffer;
begin

 // The controller can reuse its first normalization buffer after computing both gates.
 Source:=aInput;
 if Controlled then begin
  Controls.Source[0]:=Source;
  Controls.RecordControls(aGPU,Controls.Normal);
  Source:=Controls.Normal;
  aGPU.RecordKernel(Normalize,[Source,Scales,aOutput],
                    ['count','rows','xCount1','xCount2','yCount1','yCount2','epsilon'],
                    [Width,1,1,1,1,1,PPasLLMUInt32(@Epsilon)^],1);
 end else begin
  aGPU.RecordKernel(Normalize,[aOutput,Bank,Scales,Source],['width','epsilon'],[Width,PPasLLMUInt32(@Epsilon)^],1);
 end;

 // Each router row reads the prefix and writes a disjoint score after it.
 if assigned(Matrix) then begin
  Matrix.RecordProjection(aGPU,Project,aOutput,aOutput,Width);
 end else begin
  aGPU.RecordKernel(Project,[aOutput,Dense,aOutput],['depth','count','branches','target0','floatWeights'],
                    [Width,Rows,1,Width,1],(Rows+3) div 4);
 end;

end;

// Keep the message on the device until the router has scored the normalized expert input.
function TPasLLMInklingDecoder.TryProjectControlledRouter(const aLayer:TPasLLMInt32;const aRouter:string;
                                                          const aInput,aMessage:TPasLLMFloatDynamicArray;
                                                          out aNormal,aScores:TPasLLMFloatDynamicArray):boolean;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Router:TPasLLMInklingRouterBatch;
    Combined:TPasLLMFloatDynamicArray;
begin

 result:=false;
 GPU:=fWeights.DeviceForLayer(aRouter);
 if not assigned(GPU) then begin
  exit;
 end;

 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try

  if not Router.Resolve(self,Context,aLayer,aRouter,true) then begin
   exit;
  end;

  // One readback holds both the normalized expert input and the router scores.
  SetLength(Combined,fWidth+Router.Rows);
  Router.Controls.Upload(fWeights,Context,[aInput],[aMessage],Combined);
  GPU.BeginKernelBatch;
  try
   Router.RecordRouter(GPU,Router.Controls.Source[0],fWeights.VectorOutput);
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

  Context.ReadBuffer(fWeights.VectorOutput,0,pointer(Combined),length(Combined)*SizeOf(TPasLLMFloat));
  aNormal:=copy(Combined,0,fWidth);
  aScores:=copy(Combined,fWidth,Router.Rows);
  fWeights.CountResident(Router.Tiles);
  result:=true;

 finally
  Context.Lock.Release;
 end;

end;

// The correction bias selects experts; only the uncorrected sigmoid scores weight their outputs.
function TPasLLMInklingDecoder.MoE(const aLayer:TPasLLMInt32;const aInput,aMessage:TPasLLMFloatDynamicArray;var aVisit:TPasLLMInklingVisit):TPasLLMFloatDynamicArray;
var Normal,Scores,Bias,Chosen,Gate,Mid,Branch:TPasLLMFloatDynamicArray;
    Products,Inputs,Outputs:TPasLLMFloatDynamicArrayDynamicArray;
    Router,Prefix:string;
    Experts:TPasLLMInt32DynamicArray;
    Rank,Index,Best,Top,Inner:TPasLLMInt32;
    Total,Factor,MaxScore:TPasLLMDouble;
    GateCap,UpCap:TPasLLMFloat;

 // GGUF FP4 experts may carry an outer scale in addition to the scales inside the blocks.
 procedure ScaleExpert(var aValues:TPasLLMFloatDynamicArray;const aName:string;const aExpert:TPasLLMInt32);
 var Scale:TPasLLMFloatDynamicArray;
     Column:TPasLLMInt32;
 begin
  if fWeights.Has(aName) then begin
   Scale:=fWeights.Slice(aName,aExpert,1);
   for Column:=0 to length(aValues)-1 do begin
    aValues[Column]:=aValues[Column]*Scale[0];
   end;
  end;
 end;

begin

 Router:=Name(H(aLayer)+'mlp.gate.weight',G(aLayer)+'ffn_gate_inp.weight');

 // Reuse scores from attention or run the router separately for this placement.
 if assigned(aVisit.Scores) then begin
  Normal:=aVisit.Normal;
  Scores:=aVisit.Scores;
 end else if (not assigned(aMessage)) or (not TryProjectControlledRouter(aLayer,Router,aInput,aMessage,Normal,Scores)) then begin

  if assigned(aMessage) then begin
   Normal:=Control(aLayer,3,aInput,aMessage);
  end else begin
   Normal:=aInput;
  end;
  Normal:=Norm(Normal,fMLPNorms[aLayer],fEpsilon);
  Scores:=fWeights.Linear(Router,Normal);

 end;

 // Rank by the biased scores and retain the original probabilities of the selected experts.
 Bias:=fWeights.Read(Name(H(aLayer)+'mlp.gate.bias',G(aLayer)+'exp_probs_b.bias'));
 Top:=TPasJSON.GetInt64(fConfig.Properties['num_experts_per_tok'],8);
 Need((length(Scores)=length(Bias)) and (Top>0) and (Top<=length(Scores)),'router dimensions');
 SetLength(Experts,Top);
 SetLength(Chosen,Top);
 fWeights.Activate(pointer(Scores),length(Scores),TPasLLMActivation.Sigmoid);

 Total:=0.0;
 for Rank:=0 to Top-1 do begin
  Best:=0;
  MaxScore:=-1e30;
  for Index:=0 to length(Scores)-1 do begin
   if (Scores[Index]+Bias[Index])>MaxScore then begin
    Best:=Index;
    MaxScore:=Scores[Index]+Bias[Index];
   end;
  end;
  Experts[Rank]:=Best;
  Chosen[Rank]:=Scores[Best];
  Total:=Total+Chosen[Rank];
  Scores[Best]:=-1e35;
 end;

 GateCap:=TPasJSON.GetNumber(fConfig.Properties['mlp_gate_softcap'],4.0);
 UpCap:=TPasJSON.GetNumber(fConfig.Properties['mlp_up_softcap'],25.0);
 Need((GateCap>0.0) and (UpCap>0.0),'expert activation softcap');
 Factor:=TPasJSON.GetNumber(fConfig.Properties['route_scale'],8.0)/(Total+1e-20);

 if TryRoutedExperts(aLayer,Experts,Normal,Chosen,Factor,GateCap,UpCap,aVisit,result) then begin
  exit;
 end;

 // All selected experts see the same normalized input. Their outputs retain the order of selection.
 Prefix:=G(aLayer)+'ffn_';
 if not fWeights.TryHostBatch([Prefix+'gate_up_exps.weight'],[Normal],fWidth,Experts,Products) then begin
  Products:=nil;
 end;
 SetLength(Inputs,Top);
 for Rank:=0 to Top-1 do begin
  if assigned(Products) then begin
   Gate:=Products[Rank];
   ScaleExpert(Gate,Prefix+'gate_up_exps.scale',Experts[Rank]);
  end else begin
   Gate:=Expert(aLayer,Experts[Rank],true,Normal);
  end;
  Inner:=length(Gate) div 2;
  Need((Inner>0) and (length(Gate)=(2*Inner)),'expert activation width');
  SetLength(Mid,Inner);
  Move(Gate[0],Mid[0],Inner*SizeOf(TPasLLMFloat));
  fWeights.Activate(pointer(Mid),Inner,TPasLLMActivation.Sigmoid);
  fWeights.Activate(pointer(Gate),Inner,TPasLLMActivation.SoftCap,GateCap);
  fWeights.Activate(@Gate[Inner],Inner,TPasLLMActivation.SoftCap,UpCap);
  for Index:=0 to Inner-1 do begin
   Mid[Index]:=(Gate[Index]*Mid[Index])*Gate[Inner+Index];
  end;
  Inputs[Rank]:=Mid;
  Mid:=nil;
 end;

 // Each selected down matrix consumes its own gated input.
 if (not assigned(Products)) or (not fWeights.TryHostBatch([Prefix+'down_exps.weight'],Inputs,length(Inputs[0]),Experts,Outputs)) then begin
  Outputs:=nil;
 end;
 result:=nil;
 SetLength(result,fWidth);
 for Rank:=0 to Top-1 do begin
  if assigned(Outputs) then begin
   Branch:=Outputs[Rank];
   ScaleExpert(Branch,Prefix+'down_exps.scale',Experts[Rank]);
  end else begin
   Branch:=Expert(aLayer,Experts[Rank],false,Inputs[Rank]);
  end;
  Need(length(Branch)=fWidth,'expert output width');
  for Index:=0 to fWidth-1 do begin
   result[Index]:=result[Index]+((Chosen[Rank]*Factor)*Branch[Index]);
  end;
 end;

end;

// Keep the low-rank representation and both gates on the device until the message is mixed.
function TPasLLMInklingDecoder.ControlWeight(const aLayer,aSlot:TPasLLMInt32;const aPart:string):string;
var HP,GP:string;
begin
 HP:=((H(aLayer)+'controllers.')+HFCtrl[aSlot])+'.';
 GP:=((G(aLayer)+'loop_')+GGCtrl[aSlot])+'_ctrl_';
 result:=Name((HP+aPart)+'_weight',(GP+aPart)+'.weight');
end;

function TPasLLMInklingControlBatch.Resolve(const aDecoder:TPasLLMInklingDecoder;const aLayer,aFirst,aCount:TPasLLMInt32):boolean;
var Index,Slot,ForgetRows,GainRows:TPasLLMInt32;
begin

 result:=false;
 Width:=aDecoder.fWidth;
 Epsilon:=aDecoder.fEpsilon;
 Count:=aCount;
 MaxRank:=0;
 if Width>(65535*4) then begin
  exit;
 end;

 // Resolve every member before uploading. Cold and partly resident groups can still fall back individually.
 for Index:=0 to Count-1 do begin
  Slot:=aFirst+Index;
  Down[Index]:=aDecoder.fWeights.CachedDenseMatrix(aDecoder.ControlWeight(aLayer,Slot,'down'),2*Width,Rank[Index]);
  if (not assigned(Down[Index])) or (Rank[Index]>(65535*4)) then begin
   exit;
  end;

  Forget[Index]:=aDecoder.fWeights.CachedDenseMatrix(aDecoder.ControlWeight(aLayer,Slot,'forget'),Rank[Index],ForgetRows);
  Gain[Index]:=aDecoder.fWeights.CachedDenseMatrix(aDecoder.ControlWeight(aLayer,Slot,'gain'),Rank[Index],GainRows);
  if (not assigned(Forget[Index])) or (not assigned(Gain[Index])) or (ForgetRows<>Width) or (GainRows<>Width) then begin
   exit;
  end;
  MaxRank:=max(MaxRank,Rank[Index]);
 end;

 result:=true;

end;

procedure TPasLLMInklingControlBatch.Upload(const aWeights:TPasLLMLanguageWeights;const aContext:TPasLLMGPUContext;
                                            const aInputs,aMessages:array of TPasLLMFloatDynamicArray;
                                            const aOutput:TPasLLMFloatDynamicArray);
var Joined:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
begin

 SetLength(Joined,2*Width);
 for Index:=0 to Count-1 do begin
  Need((length(aInputs[Index])=Width) and (length(aMessages[Index])=Width),'controller input shape');
  Move(aInputs[Index][0],Joined[0],Width*SizeOf(TPasLLMFloat));
  Move(aMessages[Index][0],Joined[Width],Width*SizeOf(TPasLLMFloat));
  if Index=0 then begin
   aWeights.PrepareVectors(aContext,Joined,aOutput);
   Source[Index]:=aWeights.VectorInput;
  end else begin
   Source[Index]:=aWeights.UploadVector(aContext,Index,Joined);
  end;
 end;

 Workspace(aWeights,aContext,0,false);

end;

function TPasLLMInklingControlBatch.Workspace(const aWeights:TPasLLMLanguageWeights;const aContext:TPasLLMGPUContext;const aBase:TPasLLMInt32;
                                             const aOptional:boolean):boolean;
begin

 Normal:=aWeights.Scratch(aContext,aBase,2*Width,aOptional);
 Low:=aWeights.Scratch(aContext,aBase+1,MaxRank,aOptional);
 Gates:=aWeights.Scratch(aContext,aBase+2,2*Width,aOptional);
 result:=assigned(Normal) and assigned(Low) and assigned(Gates);
 if not result then begin
  exit;
 end;

 Normalize:=aContext.GetKernel('rmsnorm',['hasWeights'],[0]);
 Project:=aContext.GetKernel('condvector',[],[]);
 MixGates:=aContext.GetKernel('inklingcontrol',[],[]);

end;

procedure TPasLLMInklingControlBatch.RecordControls(const aGPU:TPasLLMBackendGPU;const aTarget:TPasLLMGPUBuffer);
var Index:TPasLLMInt32;

 // Each workgroup projects four FP32 rows to consecutive channels of its destination.
 procedure ProjectRows(const aSource,aMatrix,aTarget:TPasLLMGPUBuffer;const aWidth,aRows,aOffset:TPasLLMInt32;const aBarrier:boolean);
 begin
  aGPU.RecordKernel(Project,[aSource,aMatrix,aTarget],['depth','count','branches','target0','floatWeights'],
                   [aWidth,aRows,1,aOffset,1],(aRows+3) div 4,1,1,aBarrier);
 end;

begin

 for Index:=0 to Count-1 do begin

  // Normalize both rows and share their down projection between the forget and gain gates.
  aGPU.RecordKernel(Normalize,[Source[Index],Source[Index],Normal],
                    ['count','rows','xCount1','xCount2','xStride1','yCount1','yCount2','yStride1','epsilon'],
                    [Width,2,2,1,Width,2,1,Width,PPasLLMUInt32(@Epsilon)^],2);
  ProjectRows(Normal,Down[Index],Low,2*Width,Rank[Index],0,true);
  ProjectRows(Low,Forget[Index],Gates,Rank[Index],Width,0,false);
  ProjectRows(Low,Gain[Index],Gates,Rank[Index],Width,Width,true);

  // Each controller owns a separate output span. The next one may reuse the scratch buffers.
  aGPU.RecordKernel(MixGates,[Source[Index],Gates,aTarget],['width','targetOffset'],[Width,Index*Width],(Width+255) div 256);

 end;

end;

function TPasLLMInklingDecoder.TryDeviceControls(const aLayer,aSlot:TPasLLMInt32;const aInputs,aMessages:array of TPasLLMFloatDynamicArray;
                                                 var aOutputs:array of TPasLLMFloatDynamicArray):boolean;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Batch:TPasLLMInklingControlBatch;
    Combined:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
begin

 result:=false;
 GPU:=fWeights.DeviceForLayer(ControlWeight(aLayer,aSlot,'down'));
 if not assigned(GPU) then begin
  exit;
 end;

 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try

  if not Batch.Resolve(self,aLayer,aSlot,length(aInputs)) then begin
   exit;
  end;

  SetLength(Combined,Batch.Count*fWidth);
  Batch.Upload(fWeights,Context,aInputs,aMessages,Combined);
  GPU.BeginKernelBatch;
  try
   Batch.RecordControls(GPU,fWeights.VectorOutput);
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);

  Context.ReadBuffer(fWeights.VectorOutput,0,pointer(Combined),length(Combined)*SizeOf(TPasLLMFloat));
  if Batch.Count=1 then begin
   aOutputs[0]:=Combined;
  end else begin
   for Index:=0 to Batch.Count-1 do begin
    aOutputs[Index]:=copy(Combined,Index*fWidth,fWidth);
   end;
  end;
  fWeights.CountResident(3*Batch.Count);
  result:=true;

 finally
  Context.Lock.Release;
 end;

end;

// Cross-pass messages modulate the normalized attention and MLP inputs independently.
function TPasLLMInklingDecoder.Control(const aLayer,aSlot:TPasLLMInt32;const aInput,aMessage:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Normal,Joined,Low,Forget,Gain:TPasLLMFloatDynamicArray;
    Outputs:array[0..0] of TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
begin

 Need((length(aInput)=fWidth) and (length(aMessage)=fWidth),'controller input shape');
 if TryDeviceControls(aLayer,aSlot,[aInput],[aMessage],Outputs) then begin
  result:=Outputs[0];
  exit;
 end;

 // Normalize and join the two rows for the individually placed projections.
 Normal:=Norm(aInput,nil,fEpsilon);
 SetLength(Joined,2*fWidth);
 Move(Normal[0],Joined[0],fWidth*SizeOf(TPasLLMFloat));
 Normal:=Norm(aMessage,nil,fEpsilon);
 Move(Normal[0],Joined[fWidth],fWidth*SizeOf(TPasLLMFloat));

 Low:=fWeights.Linear(ControlWeight(aLayer,aSlot,'down'),Joined);
 Forget:=fWeights.Linear(ControlWeight(aLayer,aSlot,'forget'),Low);
 Gain:=fWeights.Linear(ControlWeight(aLayer,aSlot,'gain'),Low);
 Need((length(Forget)=fWidth) and (length(Gain)=fWidth),'message gate shape');

 result:=nil;
 SetLength(result,fWidth);
 fWeights.Activate(pointer(Forget),fWidth,TPasLLMActivation.SoftCap,1.0);
 fWeights.Activate(pointer(Gain),fWidth,TPasLLMActivation.SoftCap,1.0);
 for Index:=0 to fWidth-1 do begin
  result[Index]:=((1.0-Forget[Index])*aInput[Index])+(Gain[Index]*aMessage[Index]);
 end;

end;

// Keep the four read-only cross-pass queries together for the lifetime of the decoder.
function TPasLLMInklingDecoder.LoopQueries(const aLayer:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Slot,Row:TPasLLMInt32;
    Table:string;
    Values:TPasLLMFloatDynamicArray;
begin

 result:=fLoopQueries[aLayer];
 if assigned(result) then begin
  exit;
 end;

 // GGUF stores all four rows together. HF separates the K/V and query/output pairs.
 if fWeights.GGUF then begin
  result:=fWeights.Read(G(aLayer)+'loop_msg_query.weight');
  Need(length(result)=(4*fWidth),'loop query width');
 end else begin

  SetLength(result,4*fWidth);
  for Slot:=0 to 3 do begin

   if (Slot=0) or (Slot=3) then begin
    Table:=HF+'middle_cycle_cross_pass_queries';
   end else begin
    Table:=HF+'middle_cycle_cross_pass_kv_queries';
   end;

   Row:=((aLayer-fStart)*2)+ord(Slot>=2);
   Values:=fWeights.Slice(Table,TPasLLMInt64(Row)*fWidth,fWidth);
   Need(length(Values)=fWidth,'loop query width');
   Move(Values[0],result[Slot*fWidth],fWidth*SizeOf(TPasLLMFloat));

  end;

 end;

 fLoopQueries[aLayer]:=result;

end;

procedure TPasLLMInklingDecoder.PrepareLayer(const aLayer:TPasLLMInt32;const aInput:TPasLLMFloatDynamicArray;
                                             var aBlocks:TPasLLMFloatDynamicArrayDynamicArray;var aVisit:TPasLLMInklingVisit);
var Sources:TPasLLMFloatDynamicArrayDynamicArray;
    Axis,Offset:TPasLLMInt32;
begin

 // All attention queries for this visit see the same residual sources.
 if (aLayer>0) and (not assigned(fAttentionQueries[aLayer])) then begin
  fAttentionQueries[aLayer]:=fWeights.Read(Name((HF+'attn_res.attn_queries.')+IntToStr(aLayer-1),G(aLayer)+'attn_res_query.weight'));
 end;
 Sources:=ResidualBank(aBlocks,0,aInput);
 for Axis:=0 to 2 do begin

  if aLayer=0 then begin
   aVisit.Inputs[Axis]:=aInput;
  end else if (fLocal[aLayer]<>0) and (Axis>0) then begin
   aVisit.Inputs[Axis]:=aVisit.Inputs[0];
  end else begin
   Offset:=Axis*fWidth;
   aVisit.Inputs[Axis]:=Mix(fAttentionQueries[aLayer],Offset,Sources);
  end;

 end;

 // At block boundaries the normalized old input joins the bank, and the attention output starts the new residual.
 if (aLayer mod fBlock)=0 then begin
  SetLength(aBlocks,length(aBlocks)+1);
  aBlocks[length(aBlocks)-1]:=Sources[length(Sources)-1];
 end else begin
  aVisit.Skip:=aInput;
 end;
 aVisit.Blocks:=aBlocks;
 if assigned(aVisit.Messages) then begin
  aVisit.Message:=aVisit.Messages[3];
 end;

end;

function TPasLLMInklingDecoder.Layer(const aLayer,aCache,aPosition:TPasLLMInt32;var aVisit:TPasLLMInklingVisit):TPasLLMFloatDynamicArray;
var Residual,Part:TPasLLMFloatDynamicArray;
begin

 // Keep stable host copies for the ordinary mix and the resident router.
 if not assigned(fMLPNorms[aLayer]) then begin
  fMLPNorms[aLayer]:=fWeights.Read(Name(H(aLayer)+'mlp_norm.weight',G(aLayer)+'ffn_norm.weight'));
 end;
 if not assigned(fMLPQueries[aLayer]) then begin
  fMLPQueries[aLayer]:=fWeights.Read(Name((HF+'attn_res.mlp_queries.')+IntToStr(aLayer),G(aLayer)+'ffn_res_query.weight'));
 end;
 Need(length(fMLPNorms[aLayer])=fWidth,'MLP normalization width');
 Need(length(fMLPQueries[aLayer])>=fWidth,'MLP residual query width');

 aVisit.Position:=aPosition;
 aVisit.Cache:=@fCache[aCache];
 Residual:=Attention(aLayer,aPosition,aVisit.Cache,aVisit.Inputs,aVisit.Messages,aVisit);
 if not aVisit.Filtered[2] then begin
  Residual:=Convolve(aLayer,aPosition,2,1,@fCache[aCache],Residual,nil);
 end;
 Part:=nil;
 if (not assigned(aVisit.Scores)) and (not assigned(aVisit.ExpertOutput)) then begin
  if assigned(aVisit.Skip) then begin
   Residual:=Add(aVisit.Skip,Residual);
  end;
  Part:=Mix(fMLPQueries[aLayer],0,ResidualBank(aVisit.Blocks,0,Residual));
 end;

 if assigned(aVisit.ExpertOutput) then begin
  Part:=aVisit.ExpertOutput;
 end else begin
  Part:=MoE(aLayer,Part,aVisit.Message,aVisit);
 end;
 if not aVisit.Filtered[3] then begin
  Part:=Convolve(aLayer,aPosition,3,1,aVisit.Cache,Part,nil);
 end;
 result:=Add(Residual,Part);

end;

procedure TPasLLMInklingDecoder.Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                                     const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray);
var Rows:TPasLLMFloatDynamicArrayDynamicArray;
begin
 StepBlock([aToken],aPosition,Rows,aEmbedding);
 aHidden:=Rows[0];
end;

// Visit a cache chronologically for all prompt rows before advancing to the next layer.
procedure TPasLLMInklingDecoder.StepBlock(const aTokens:array of TPasLLMInt32;const aPosition:TPasLLMInt32;
                                          out aRows:TPasLLMFloatDynamicArrayDynamicArray;const aEmbedding:TPasLLMFloatDynamicArray);
type TPasLLMPromptRow=record
      State:TPasLLMFloatDynamicArray;
      Prelude:TPasLLMFloatDynamicArray;
      Blocks:TPasLLMFloatDynamicArrayDynamicArray;
      PreludeBlocks:TPasLLMFloatDynamicArrayDynamicArray;
      Bank:TPasLLMFloatDynamicArrayDynamicArray;
     end;
     PPasLLMPromptRow=^TPasLLMPromptRow;
     TPasLLMPromptRows=array of TPasLLMPromptRow;
var Rows:TPasLLMPromptRows;
    Row:PPasLLMPromptRow;
    Pass,LayerIndex,Index:TPasLLMInt32;
    NormWeights,Query:TPasLLMFloatDynamicArray;
    Embedding:string;

 procedure Visit(const aLayer,aCache:TPasLLMInt32;const aControlled:boolean);
 var Slot,RowIndex:TPasLLMInt32;
     Item:PPasLLMPromptRow;
     Queries:TPasLLMFloatDynamicArray;
     Visits:TPasLLMInklingVisits;
     LayerVisit:PPasLLMInklingVisit;
 begin

  // Only repeated visits receive cross-pass messages.
  Queries:=nil;
  SetLength(Visits,length(Rows));
  if aControlled then begin
   Queries:=LoopQueries(aLayer);
  end;

  // Each position reads its own previous pass and advances the shared cache chronologically.
  for RowIndex:=0 to length(Rows)-1 do begin

   Item:=@Rows[RowIndex];
   LayerVisit:=@Visits[RowIndex];
   if aControlled then begin
    SetLength(LayerVisit^.Messages,4);
    for Slot:=0 to 3 do begin
     LayerVisit^.Messages[Slot]:=Mix(Queries,Slot*fWidth,Item^.Bank);
    end;
   end;
   PrepareLayer(aLayer,Item^.State,Item^.Blocks,LayerVisit^);

  end;

  // The verification block shares projection weights across positions before the temporal filters advance.
  if Verifying and (length(Rows)>1) then begin
   ProjectAttentionRows(aLayer,Visits);
  end;
  for RowIndex:=0 to length(Rows)-1 do begin
   Rows[RowIndex].State:=Layer(aLayer,aCache,aPosition+RowIndex,Visits[RowIndex]);
   if Verifying then begin
    CaptureVerifyStates(RowIndex,aCache,LayerStates(aCache));
   end;
  end;

 end;

begin

 Need((aPosition=fNext) and (aPosition>=0) and (length(aTokens)>0),'incremental token position');
 SetLength(Rows,length(aTokens));

 // An image supplies its own embedding. Text rows share their normalization weights.
 if length(aEmbedding)>0 then begin
  Need((length(Rows)=1) and (length(aEmbedding)=fWidth),'image embedding width');
  Rows[0].State:=aEmbedding;
 end else begin
  Embedding:=Name(HF+'embed.weight','token_embd.weight');
  NormWeights:=ReadNorm(Name(HF+'embed_norm.weight','token_embd_norm.weight'));
  for Index:=0 to length(Rows)-1 do begin
   Rows[Index].State:=Norm(fWeights.Slice(Embedding,TPasLLMInt64(aTokens[Index])*fWidth,fWidth),NormWeights,fEpsilon);
  end;
 end;

 // Save the prelude for each position before entering the repeated layers.
 for LayerIndex:=0 to fStart-1 do begin
  Visit(LayerIndex,LayerIndex,false);
 end;
 for Index:=0 to length(Rows)-1 do begin
  Row:=@Rows[Index];
  Row^.Prelude:=Row^.State;
  Row^.PreludeBlocks:=copy(Row^.Blocks);
 end;

 // The first loop pass has no messages. Later passes restart from the prelude with distinct caches.
 for Pass:=0 to fPasses-1 do begin

  if Pass>0 then begin
   for Index:=0 to length(Rows)-1 do begin
    Row:=@Rows[Index];
    Row^.Bank:=ResidualBank(Row^.Blocks,length(Row^.PreludeBlocks)+1,Row^.State);
    Row^.State:=Row^.Prelude;
    Row^.Blocks:=copy(Row^.PreludeBlocks);
   end;
  end;

  for LayerIndex:=fStart to fStop-1 do begin
   if Pass=0 then begin
    Visit(LayerIndex,LayerIndex,false);
   end else begin
    Visit(LayerIndex,(fLayers+((Pass-1)*(fStop-fStart)))+(LayerIndex-fStart),true);
   end;
  end;
 end;

 // Complete the remaining layers and expose one normalized hidden state per position.
 for LayerIndex:=fStop to fLayers-1 do begin
  Visit(LayerIndex,LayerIndex,false);
 end;

 Query:=fWeights.Read(Name(HF+'attn_res.output_query','output_res_query.weight'));
 NormWeights:=ReadNorm(Name(HF+'norm.weight','output_norm.weight'));
 SetLength(aRows,length(Rows));
 for Index:=0 to length(Rows)-1 do begin
  Row:=@Rows[Index];
  Row^.State:=Mix(Query,0,ResidualBank(Row^.Blocks,0,Row^.State));
  CaptureVerifyHidden(Index,Row^.State);
  aRows[Index]:=Norm(Row^.State,NormWeights,fEpsilon);
 end;
 inc(fNext,length(Rows));

end;

procedure TPasLLMInklingDecoder.VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                          out aRows:TPasLLMFloatDynamicArrayDynamicArray);
begin
 StepBlock(aTokens,aPosition,aRows);
end;

function TPasLLMInklingDecoder.OutputWeight:string;
begin
 result:=Name(HF+'unembed.weight','output.weight');
end;

function TPasLLMInklingDecoder.OutputSoftCap:TPasLLMFloat;
begin
 result:=TPasJSON.GetNumber(fConfig.Properties['final_logit_softcapping'],30.0);
end;

function TPasLLMInklingDecoder.OutputVocabulary(const aProjected:TPasLLMInt32):TPasLLMInt32;
var Count:TPasLLMInt64;
begin
 // Expose only token IDs from the active vocabulary.
 Count:=TPasJSON.GetInt64(fConfig.Properties['unpadded_vocab_size'],aProjected);
 Need((Count>0) and (Count<=aProjected),'unpadded vocabulary');
 result:=Count;
end;

function TPasLLMInklingDecoder.Logits(const aHidden:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
begin
 result:=inherited Logits(aHidden);
 SetLength(result,OutputVocabulary(length(result)));
end;

function TPasLLMInklingDecoder.EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
begin
 result:=PasLLMInklingImage(fWeights,fRootConfig.Properties['vision_config'] as TPasJSONItemObject,aImage);
end;

end.
