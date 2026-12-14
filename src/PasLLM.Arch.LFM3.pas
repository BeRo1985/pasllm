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
unit PasLLM.Arch.LFM3;
{$i PasLLM.inc}

interface

uses PasJSON,PasLLM.Types,PasLLM.Arch.Language;

type TPasLLMLFM3LayerKind=(Convolution,FullAttention,SlidingAttention);

     TPasLLMLFM3Layer=record
      Prefix:string;
      Kind:TPasLLMLFM3LayerKind;
      OperatorNorm:TPasLLMFloatDynamicArray;
      FFNNorm:TPasLLMFloatDynamicArray;
      PostOperatorNorm:TPasLLMFloatDynamicArray;
      PostFFNNorm:TPasLLMFloatDynamicArray;
      BlockNorms:TPasLLMFloatDynamicArray;
      QueryNorm:TPasLLMFloatDynamicArray;
      KeyNorm:TPasLLMFloatDynamicArray;
      Filter:TPasLLMFloatDynamicArray;
      InputBias:TPasLLMFloatDynamicArray;
      ConvBias:TPasLLMFloatDynamicArray;
      OutputBias:TPasLLMFloatDynamicArray;
      History:TPasLLMFloatDynamicArray;
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
     end;
     PPasLLMLFM3Layer=^TPasLLMLFM3Layer;
     TPasLLMLFM3Layers=array of TPasLLMLFM3Layer;

     { TPasLLMLFM3Decoder }

     TPasLLMLFM3Decoder=class(TPasLLMLanguageDecoder)
      private
       fLayers:TPasLLMLFM3Layers;
       fWidth:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fKVHeads:TPasLLMInt32;
       fHeadWidth:TPasLLMInt32;
       fWindow:TPasLLMInt32;
       fKernel:TPasLLMInt32;
       fVocab:TPasLLMInt32;
       fContext:TPasLLMInt32;
       fPosition:TPasLLMInt32;
       fEpsilon:TPasLLMFloat;
       fSandwich:boolean;
       fUseConvBias:boolean;
       fEmbedding:string;
       fOutput:string;
       fFullFrequencies:TPasLLMFloatDynamicArray;
       fSlidingFrequencies:TPasLLMFloatDynamicArray;
       fFinalNorm:TPasLLMFloatDynamicArray;
       function Name(const aHF,aGG:string):string;
       function Count(const aField:string):TPasLLMInt32;
       function Frequencies(const aKind:string):TPasLLMFloatDynamicArray;
       procedure LoadLayer(var aLayer:TPasLLMLFM3Layer);
       function PrepareKV(var aLayer:TPasLLMLFM3Layer;const aKVWidth,aPosition:TPasLLMInt32;out aRows,aSlot:TPasLLMInt32;
                          const aOnHost:boolean=false):boolean;
       procedure WriteRotaryTable(const aLayer:TPasLLMLFM3Layer;const aRoPE,aOffset:TPasLLMInt32;
                                  var aTable:TPasLLMFloatDynamicArray);
       function DeviceLayers(const aFirst,aRoPE:TPasLLMInt32;var aHidden:TPasLLMFloatDynamicArray;
                             out aNextAttempt:TPasLLMInt32):TPasLLMInt32;
       function DevicePromptLayer(var aLayer:TPasLLMLFM3Layer;var aHidden:TPasLLMFloatDynamicArray;
                                  const aLayerIndex,aPositions,aRoPE:TPasLLMInt32):boolean;
       procedure Normalize(var aData:TPasLLMFloatDynamicArray;const aWeight:TPasLLMFloatDynamicArray);
       function NormalizedInput(const aLayer:TPasLLMLFM3Layer;const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function Convolve(var aLayer:TPasLLMLFM3Layer;const aInput:TPasLLMFloatDynamicArray;
                         out aComplete:boolean):TPasLLMFloatDynamicArray;
       function FilterRow(var aLayer:TPasLLMLFM3Layer;var aProjected:TPasLLMFloatDynamicArray;
                          const aSlot:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function AttentionRow(var aLayer:TPasLLMLFM3Layer;var aQuery,aKey:TPasLLMFloatDynamicArray;
                             const aValue,aGate:TPasLLMFloatDynamicArray;const aRoPE,aRows,aSlot:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Attend(var aLayer:TPasLLMLFM3Layer;const aInput:TPasLLMFloatDynamicArray;
                       const aRoPE:TPasLLMInt32;out aComplete:boolean):TPasLLMFloatDynamicArray;
       function ProjectFFN(const aLayer:TPasLLMLFM3Layer;const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       function StatesAt(const aFirst,aLast,aPosition:TPasLLMInt32):TPasLLMLanguageStates;
      protected
       function LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates; override;
       function OutputWeight:string; override;
       procedure VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                            out aRows:TPasLLMFloatDynamicArrayDynamicArray); override;
      public
       constructor Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject); override;
       destructor Destroy; override;
       procedure Reset; override;
       function CachedPositions:TPasLLMInt32; override;
       function MutableStates:TPasLLMLanguageStates; override;
       procedure Truncate(const aPosition:TPasLLMInt32); override;
       procedure Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                      const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray); override;
       procedure StepBlock(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                           out aRows:TPasLLMFloatDynamicArrayDynamicArray);
       function EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens; override;
       function Logits(const aHidden:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray; override;
     end;

implementation

uses SysUtils,Math,PasLLM.Arch.HeartMuLa.Transformer,PasLLM.Backend.GPU;

// All buffer references belong to the locked device cache for the duration of one layer.
type TPasLLMLFM3DeviceBlock=record
      GPU:TPasLLMBackendGPU;
      Width:TPasLLMInt32;
      Epsilon:TPasLLMFloat;
      Scales:TPasLLMGPUBuffer;
      NormalizeKernel:TPasLLMGPUKernel;
      ActivateKernel:TPasLLMGPUKernel;
      Gate:TPasLLMPackedMatrix;
      Up:TPasLLMPackedMatrix;
      Down:TPasLLMPackedMatrix;
      Residual:TPasLLMGPUBuffer;
      Branch:TPasLLMGPUBuffer;
      GateValues:TPasLLMGPUBuffer;
      UpValues:TPasLLMGPUBuffer;
      Tiles:TPasLLMInt32;
      Positions:TPasLLMInt32;
      function Prepare(const aDecoder:TPasLLMLFM3Decoder;const aGPU:TPasLLMBackendGPU;var aLayer:TPasLLMLFM3Layer;
                       const aSharedWorkspace:boolean=false):boolean;
      procedure Norm(const aInput,aOutput,aResidual:TPasLLMGPUBuffer;const aWeight:TPasLLMInt32);
      procedure BeginOperator(const aInput:TPasLLMGPUBuffer;out aSource,aTarget:TPasLLMGPUBuffer);
      procedure Finish(const aInput,aOutput:TPasLLMGPUBuffer);
     end;

     TPasLLMLFM3Matrices=record
      Input:TPasLLMPackedMatrix;
      Output:TPasLLMPackedMatrix;
      Key:TPasLLMPackedMatrix;
      Value:TPasLLMPackedMatrix;
      Gate:TPasLLMPackedMatrix;
      Tiles:TPasLLMInt32;
      Partials:TPasLLMGPUBuffer;
      function Resolve(const aDecoder:TPasLLMLFM3Decoder;const aLayer:TPasLLMLFM3Layer):boolean;
      procedure RecordConvolution(const aDecoder:TPasLLMLFM3Decoder;const aGPU:TPasLLMBackendGPU;
                                  const aSource,aTarget,aRaw,aFiltered,aFilter,aHistory,aInputBias,aConvBias:TPasLLMGPUBuffer;
                                  const aCurrent:TPasLLMInt32;const aPacked:boolean);
      procedure RecordAttention(const aDecoder:TPasLLMLFM3Decoder;const aGPU:TPasLLMBackendGPU;
                                const aSource,aTarget,aRaw,aTable,aQueries,aKeys,aValues,aAttended:TPasLLMGPUBuffer;
                                const aRows,aSlot,aTableStart:TPasLLMInt32;const aPacked:boolean);
     end;

     TPasLLMLFM3PreparedLayer=record
      Matrices:TPasLLMLFM3Matrices;
      Block:TPasLLMLFM3DeviceBlock;
      Filter:TPasLLMGPUBuffer;
      History:TPasLLMGPUBuffer;
      Keys:TPasLLMGPUBuffer;
      Values:TPasLLMGPUBuffer;
      Rows:TPasLLMInt32;
      Slot:TPasLLMInt32;
      TableStart:TPasLLMInt32;
     end;
     PPasLLMLFM3PreparedLayer=^TPasLLMLFM3PreparedLayer;
     TPasLLMLFM3PreparedLayers=array of TPasLLMLFM3PreparedLayer;

function TPasLLMLFM3Matrices.Resolve(const aDecoder:TPasLLMLFM3Decoder;const aLayer:TPasLLMLFM3Layer):boolean;
var Weights:TPasLLMLanguageWeights;
    Width,KVWidth:TPasLLMInt32;
begin

 result:=false;
 Weights:=aDecoder.fWeights;
 if not Weights.GGUF then begin
  exit;
 end;

 // The packed path records only complete operators of the expected shape.
 if aLayer.Kind=TPasLLMLFM3LayerKind.Convolution then begin
  Input:=Weights.CachedMatrix(aLayer.Prefix+'shortconv.in_proj.weight');
  Output:=Weights.CachedMatrix(aLayer.Prefix+'shortconv.out_proj.weight');
  result:=assigned(Input) and assigned(Output) and (Input.Width=aDecoder.fWidth) and
          (Input.Rows=(3*aDecoder.fWidth)) and (Output.Width=aDecoder.fWidth) and (Output.Rows=aDecoder.fWidth);
  if result then begin
   Tiles:=length(Input.Tiles)+length(Output.Tiles);
  end;
 end else begin
  Width:=aDecoder.fHeads*aDecoder.fHeadWidth;
  KVWidth:=aDecoder.fKVHeads*aDecoder.fHeadWidth;
  Input:=Weights.CachedMatrix(aLayer.Prefix+'attn_q.weight');
  Key:=Weights.CachedMatrix(aLayer.Prefix+'attn_k.weight');
  Value:=Weights.CachedMatrix(aLayer.Prefix+'attn_v.weight');
  Gate:=Weights.CachedMatrix(aLayer.Prefix+'attn_gate.weight');
  Output:=Weights.CachedMatrix(aLayer.Prefix+'attn_output.weight');
  result:=assigned(Input) and assigned(Key) and assigned(Value) and assigned(Gate) and assigned(Output) and
          (Input.Width=aDecoder.fWidth) and (Input.Rows=Width) and (Key.Width=aDecoder.fWidth) and (Key.Rows=KVWidth) and
          (Value.Width=aDecoder.fWidth) and (Value.Rows=KVWidth) and (Gate.Width=aDecoder.fWidth) and
          (Gate.Rows=aDecoder.fHeads) and (Output.Width=Width) and (Output.Rows=aDecoder.fWidth);
  if result then begin
   Tiles:=((length(Input.Tiles)+length(Key.Tiles))+length(Value.Tiles))+(length(Gate.Tiles)+length(Output.Tiles));
  end;
 end;

end;

procedure TPasLLMLFM3Matrices.RecordConvolution(const aDecoder:TPasLLMLFM3Decoder;const aGPU:TPasLLMBackendGPU;
                                               const aSource,aTarget,aRaw,aFiltered,aFilter,aHistory,aInputBias,aConvBias:TPasLLMGPUBuffer;
                                               const aCurrent:TPasLLMInt32;const aPacked:boolean);
var Context:TPasLLMGPUContext;
    Kernel:TPasLLMGPUKernel;
begin

 Context:=aGPU.GPUContext;
 if aPacked then begin
  Input.RecordProjection(aGPU,Input.ProjectionKernel(Context),aSource,aRaw);
 end;

 // Bias-free prompt and decode convolutions use the default pipeline.
 if aDecoder.fUseConvBias then begin
  Kernel:=Context.GetKernel('liquidconv',['biased'],[1]);
 end else begin
  Kernel:=Context.GetKernel('liquidconv',[],[]);
 end;
 aGPU.RecordKernel(Kernel,[aRaw,aFilter,aHistory,aFiltered,aInputBias,aConvBias],['width','taps','current'],
                   [aDecoder.fWidth,aDecoder.fKernel,aCurrent],min(65535,1+((aDecoder.fWidth-1) div 256)));

 if aPacked then begin
  Output.RecordProjection(aGPU,Output.ProjectionKernel(Context),aFiltered,aTarget);
 end;

end;

procedure RecordAttentionRow(const aDecoder:TPasLLMLFM3Decoder;const aGPU:TPasLLMBackendGPU;
                             const aRaw,aTable,aQueries,aKeys,aValues,aAttended,aPartials:TPasLLMGPUBuffer;
                             const aRows,aSlot,aTableStart,aRawStart,aOutputStart:TPasLLMInt32;const aCopyValue:boolean);
var Context:TPasLLMGPUContext;
    Width,HeadWidth,KVWidth,Heads,KeyStart,Offset:TPasLLMInt32;
begin

 Context:=aGPU.GPUContext;
 Heads:=aDecoder.fHeads;
 HeadWidth:=aDecoder.fHeadWidth;
 Width:=Heads*HeadWidth;
 KVWidth:=aDecoder.fKVHeads*HeadWidth;
 KeyStart:=Width+Heads;
 Offset:=aSlot*KVWidth;

 // The value projection can write directly into the next cache slot.
 if aCopyValue then begin
  aGPU.RecordKernel(Context.GetKernel('copy',[],[]),[aRaw,aValues],
                    ['rows','count','aOffset','yOffset','aCount1','aCount2','yCount1','yCount2'],
                    [1,KVWidth,(aRawStart+KeyStart)+KVWidth,Offset,1,1,1,1],min(65535,1+((KVWidth-1) div 256)));
 end;

 // Normalize and rotate Q/K, attend the visible cache and apply the scalar gate for each query head.
 aGPU.RecordKernel(Context.GetKernel('qwenattentionprep',['scalarHeadGate'],[1]),[aRaw,aTable,aQueries,aKeys],
                   ['heads','width','rotary','tableOffset','keyOffset','epsilon','rawOffset'],
                   [Heads,HeadWidth,HeadWidth,aTableStart,Offset,PPasLLMUInt32(@aDecoder.fEpsilon)^,aRawStart],Heads+aDecoder.fKVHeads);
 if assigned(aPartials) and (aRows>=128) then begin
  PasLLMRecordAttentionTiles(aGPU,aQueries,aKeys,aValues,aAttended,aPartials,aRows,HeadWidth,Heads,aDecoder.fKVHeads,0);
 end else begin
  aGPU.RecordKernel(Context.GetKernel('attention',[],[]),[aQueries,aKeys,aValues,aAttended],
                    ['headDim','queryHeads','keyValueHeads','position','maximumSequenceLength','causal','columns','qStride','kStride','vStride','yStride','yOffset'],
                    [HeadWidth,Heads,aDecoder.fKVHeads,aRows-1,aRows,1,1,Width,KVWidth,KVWidth,Width,aOutputStart],Heads,1,(HeadWidth+255) div 256);
 end;
 aGPU.RecordKernel(Context.GetKernel('gated',['activation'],[8]),[aAttended,aQueries,aAttended],
                   ['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2','bOffset','aOffset','yOffset'],
                   [1,Width,1,1,1,1,1,1,Width,aOutputStart,aOutputStart],min(65535,1+((Width-1) div 256)));

end;

procedure TPasLLMLFM3Matrices.RecordAttention(const aDecoder:TPasLLMLFM3Decoder;const aGPU:TPasLLMBackendGPU;
                                             const aSource,aTarget,aRaw,aTable,aQueries,aKeys,aValues,aAttended:TPasLLMGPUBuffer;
                                             const aRows,aSlot,aTableStart:TPasLLMInt32;const aPacked:boolean);
var Context:TPasLLMGPUContext;
    Width,KVWidth:TPasLLMInt32;
begin

 Context:=aGPU.GPUContext;
 Width:=aDecoder.fHeads*aDecoder.fHeadWidth;
 KVWidth:=aDecoder.fKVHeads*aDecoder.fHeadWidth;
 if aPacked then begin
  Input.RecordProjection(aGPU,Input.ProjectionKernel(Context),aSource,aRaw,0,false);
  Gate.RecordProjection(aGPU,Gate.ProjectionKernel(Context),aSource,aRaw,Width,false);
  Key.RecordProjection(aGPU,Key.ProjectionKernel(Context),aSource,aRaw,Width+aDecoder.fHeads,false);
  Value.RecordProjection(aGPU,Value.ProjectionKernel(Context),aSource,aValues,aSlot*KVWidth);
 end;
 RecordAttentionRow(aDecoder,aGPU,aRaw,aTable,aQueries,aKeys,aValues,aAttended,Partials,aRows,aSlot,aTableStart,0,0,not aPacked);
 if aPacked then begin
  Output.RecordProjection(aGPU,Output.ProjectionKernel(Context),aAttended,aTarget);
 end;

end;

function TPasLLMLFM3DeviceBlock.Prepare(const aDecoder:TPasLLMLFM3Decoder;const aGPU:TPasLLMBackendGPU;
                                       var aLayer:TPasLLMLFM3Layer;const aSharedWorkspace:boolean):boolean;
var Weights:TPasLLMLanguageWeights;
    Context:TPasLLMGPUContext;
    Bytes:TPasLLMSizeInt;
    NormCount:TPasLLMInt64;
    MaxBytes:TPasLLMUInt64;
begin

 // The packed block handles the released bias-free operator and its four learned norms.
 result:=false;
 if (not aDecoder.fSandwich) or ((aLayer.Kind=TPasLLMLFM3LayerKind.Convolution) and aDecoder.fUseConvBias) then begin
  exit;
 end;
 GPU:=aGPU;
 Positions:=1;
 Context:=GPU.GPUContext;
 Weights:=aDecoder.fWeights;
 Width:=aDecoder.fWidth;
 Epsilon:=aDecoder.fEpsilon;
 MaxBytes:=min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange);
 NormCount:=4*TPasLLMInt64(Width);
 if (NormCount>high(TPasLLMInt32)) or ((TPasLLMUInt64(NormCount)*SizeOf(TPasLLMFloat))>MaxBytes) then begin
  exit;
 end;

 // Every projection must already be resident before the operator advances the token history.
 Gate:=Weights.CachedMatrix(aLayer.Prefix+'ffn_gate.weight');
 Up:=Weights.CachedMatrix(aLayer.Prefix+'ffn_up.weight');
 Down:=Weights.CachedMatrix(aLayer.Prefix+'ffn_down.weight');
 if (not assigned(Gate)) or (not assigned(Up)) or (not assigned(Down)) then begin
  exit;
 end;
 if (Gate.Width<>Width) or (Up.Width<>Width) or (Up.Rows<>Gate.Rows) or
    (Down.Rows<>Width) or (Down.Width<>Gate.Rows) or
    ((TPasLLMUInt64(Gate.Rows)*SizeOf(TPasLLMFloat))>MaxBytes) then begin
  exit;
 end;

 // Slots zero through two remain available to the convolution and attention operators.
 if not aSharedWorkspace then begin
  Residual:=Weights.Scratch(Context,3,Width,true);
  Branch:=Weights.Scratch(Context,4,Width,true);
  GateValues:=Weights.Scratch(Context,5,Gate.Rows,true);
  UpValues:=Weights.Scratch(Context,6,Up.Rows,true);
  if (not assigned(Residual)) or (not assigned(Branch)) or (not assigned(GateValues)) or (not assigned(UpValues)) then begin
   exit;
  end;
 end;

 // The four scales are immutable across tokens and share a single device allocation.
 if not assigned(aLayer.BlockNorms) then begin
  SetLength(aLayer.BlockNorms,NormCount);
  Bytes:=Width*SizeOf(TPasLLMFloat);
  Move(aLayer.OperatorNorm[0],aLayer.BlockNorms[0],Bytes);
  Move(aLayer.PostOperatorNorm[0],aLayer.BlockNorms[Width],Bytes);
  Move(aLayer.FFNNorm[0],aLayer.BlockNorms[2*Width],Bytes);
  Move(aLayer.PostFFNNorm[0],aLayer.BlockNorms[3*Width],Bytes);
 end;
 Scales:=Weights.StateBuffer(Context,aLayer.BlockNorms,false);
 if not assigned(Scales) then begin
  exit;
 end;

 NormalizeKernel:=Context.GetKernel('gemmanorm',[],[]);
 ActivateKernel:=Context.GetKernel('gated',[],[]);
 Tiles:=(length(Gate.Tiles)+length(Up.Tiles))+length(Down.Tiles);
 result:=true;

end;

procedure TPasLLMLFM3DeviceBlock.Norm(const aInput,aOutput,aResidual:TPasLLMGPUBuffer;const aWeight:TPasLLMInt32);
var Source:TPasLLMGPUBuffer;
begin

 Source:=aResidual;
 if not assigned(Source) then begin
  Source:=aInput;
 end;

 GPU.RecordKernel(NormalizeKernel,[aInput,Scales,aInput,Source,aOutput],
                  ['width','wOffset','weighted','addResidual','epsilon','multiplier','residualStride'],
                  [Width,aWeight*Width,1,ord(assigned(aResidual)),PPasLLMUInt32(@Epsilon)^,$3f800000,Width],Positions);

end;

procedure TPasLLMLFM3DeviceBlock.BeginOperator(const aInput:TPasLLMGPUBuffer;out aSource,aTarget:TPasLLMGPUBuffer);
begin
 // The output projection can reuse the normalized input once all input projections have consumed it.
 Norm(aInput,Branch,nil,0);
 aSource:=Branch;
 aTarget:=Branch;
end;

procedure TPasLLMLFM3DeviceBlock.Finish(const aInput,aOutput:TPasLLMGPUBuffer);
var Context:TPasLLMGPUContext;
begin

 // Keep the updated residual until the down projection has produced the second branch.
 Norm(Branch,Residual,aInput,1);
 Norm(Residual,Branch,nil,2);

 // The two independent projections feed SwiGLU, followed by the final residual addition.
 Context:=GPU.GPUContext;
 if Positions=1 then begin
  Gate.RecordProjection(GPU,Gate.ProjectionKernel(Context),Branch,GateValues,0,false);
  Up.RecordProjection(GPU,Up.ProjectionKernel(Context),Branch,UpValues);
 end else begin
  Gate.RecordRows(GPU,Branch,GateValues,Positions,0,Gate.Rows,false);
  Up.RecordRows(GPU,Branch,UpValues,Positions,0,Up.Rows);
 end;
 GPU.RecordKernel(ActivateKernel,[GateValues,UpValues,GateValues],
                  ['rows','count','aCount1','aCount2','bCount1','bCount2','yCount1','yCount2'],
                  [1,Gate.Rows*Positions,1,1,1,1,1,1],min(65535,1+(((Gate.Rows*Positions)-1) div 256)));
 if Positions=1 then begin
  Down.RecordProjection(GPU,Down.ProjectionKernel(Context),GateValues,Branch);
 end else begin
  Down.RecordRows(GPU,GateValues,Branch,Positions,0,Down.Rows);
 end;
 Norm(Branch,aOutput,Residual,3);

end;

function CheckedCount(const aCount:TPasLLMInt64):TPasLLMInt32;
begin
 if ((aCount<1) or (aCount>high(TPasLLMInt32))) or (aCount>(high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) then begin
  raise ERangeError.Create('LFM3 tensor exceeds addressable floating-point storage');
 end;
 result:=aCount;
end;

procedure RequireSize(const aData:TPasLLMFloatDynamicArray;const aCount:TPasLLMInt64;const aName:string);
begin
 if length(aData)<>aCount then begin
  raise EConvertError.Create('Invalid LFM3 dimensions for '+aName);
 end;
end;

procedure Add(var aTarget:TPasLLMFloatDynamicArray;const aValue:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Target:PPasLLMFloat;
begin
 RequireSize(aValue,length(aTarget),'residual or bias');
 for Index:=0 to length(aValue)-1 do begin
  Target:=@aTarget[Index];
  Target^:=Target^+aValue[Index];
 end;
end;

function Sigmoid(const aValue:TPasLLMFloat):TPasLLMFloat;
var Small:TPasLLMFloat;
begin
 if aValue>=0.0 then begin
  result:=1.0/(1.0+exp(-aValue));
 end else begin
  Small:=exp(aValue);
  result:=Small/(1.0+Small);
 end;
end;

{ TPasLLMLFM3Decoder }

constructor TPasLLMLFM3Decoder.Create(const aWeights:TPasLLMLanguageWeights;const aConfig:TPasJSONItemObject);
var Layer:TPasLLMInt32;
    Types:TPasJSONItemArray;
    Kind:string;
begin

 inherited Create(aWeights,aConfig);

 // Validate the widths used by the projection, the convolution ring and grouped attention.
 fWidth:=Count('hidden_size');
 fContext:=Count('max_position_embeddings');
 fHeads:=Count('num_attention_heads');
 fKVHeads:=Count('num_key_value_heads');
 fHeadWidth:=Count('head_dim');
 fWindow:=Count('sliding_window');
 fKernel:=Count('conv_L_cache');
 fVocab:=Count('vocab_size');
 fEpsilon:=TPasJSON.GetNumber(fConfig.Properties['norm_eps'],1.0e-5);
 if (((fHeads mod fKVHeads)<>0) or odd(fHeadWidth)) or (fEpsilon<=0.0) then begin
  raise EConvertError.Create('Invalid LFM3 head dimensions or RMS epsilon');
 end;
 CheckedCount(TPasLLMInt64(fWidth)*3);
 CheckedCount(TPasLLMInt64(fWidth)*fKernel);
 CheckedCount(TPasLLMInt64(fHeads)*fHeadWidth);
 fUseConvBias:=TPasJSON.GetBoolean(fConfig.Properties['conv_bias'],false);
 fSandwich:=TPasJSON.GetBoolean(fConfig.Properties['use_sandwich_norm'],true);

 // The model ties its vocabulary projection to its embedding unless a dedicated output tensor is present.
 fEmbedding:=Name('model.embed_tokens.weight','token_embd.weight');
 fOutput:=Name('lm_head.weight','output.weight');
 if not fWeights.Has(fOutput) then begin
  fOutput:=fEmbedding;
 end;
 fFullFrequencies:=Frequencies('full_attention');
 fSlidingFrequencies:=Frequencies('sliding_attention');
 fFinalNorm:=fWeights.Read(Name('model.embedding_norm.weight','output_norm.weight'));
 RequireSize(fFinalNorm,fWidth,'final RMS norm');

 // Short convolutions and the two attention variants keep independent histories in each decoder session.
 SetLength(fLayers,Count('num_hidden_layers'));
 Types:=fConfig.Properties['layer_types'] as TPasJSONItemArray;
 if (not assigned(Types)) or (Types.Count<>length(fLayers)) then begin
  raise EConvertError.Create('Missing or incomplete LFM3 layer types');
 end;
 for Layer:=0 to length(fLayers)-1 do begin
  Kind:=TPasJSON.GetString(Types.Items[Layer]);
  if Kind='conv' then begin
   fLayers[Layer].Kind:=TPasLLMLFM3LayerKind.Convolution;
  end else if Kind='full_attention' then begin
   fLayers[Layer].Kind:=TPasLLMLFM3LayerKind.FullAttention;
  end else if Kind='sliding_attention' then begin
   fLayers[Layer].Kind:=TPasLLMLFM3LayerKind.SlidingAttention;
  end else begin
   raise EConvertError.Create('Unknown LFM3 layer type '+Kind);
  end;
  fLayers[Layer].Prefix:=(Name('model.layers.','blk.')+IntToStr(Layer))+'.';
 end;

end;

destructor TPasLLMLFM3Decoder.Destroy;
var Index:TPasLLMInt32;
    Layer:PPasLLMLFM3Layer;
begin

 Reset;

 // The immutable convolution parameters remain on the device across sequence resets.
 for Index:=0 to length(fLayers)-1 do begin
  Layer:=@fLayers[Index];
  if assigned(Layer^.BlockNorms) then begin
   fWeights.ReleaseState(Layer^.BlockNorms);
  end;
  if assigned(Layer^.Filter) then begin
   fWeights.ReleaseState(Layer^.Filter);
   if fUseConvBias then begin
    fWeights.ReleaseState(Layer^.InputBias);
    fWeights.ReleaseState(Layer^.ConvBias);
   end;
  end;
 end;

 inherited Destroy;

end;

function TPasLLMLFM3Decoder.Name(const aHF,aGG:string):string;
begin
 if fWeights.GGUF then begin
  result:=aGG;
 end else begin
  result:=aHF;
 end;
end;

function TPasLLMLFM3Decoder.Count(const aField:string):TPasLLMInt32;
begin
 result:=CheckedCount(TPasJSON.GetInt64(fConfig.Properties[aField]));
end;

function TPasLLMLFM3Decoder.Frequencies(const aKind:string):TPasLLMFloatDynamicArray;
var Rope,Options:TPasJSONItemObject;
    Base,Fraction:TPasLLMDouble;
    Divisors:TPasLLMFloatDynamicArray;
    Pair,Pairs:TPasLLMInt32;
begin

 Rope:=fConfig.Properties['rope_parameters'] as TPasJSONItemObject;
 if not assigned(Rope) then begin
  raise EConvertError.Create('Missing LFM3 rotary configuration');
 end;
 Options:=Rope.Properties[aKind] as TPasJSONItemObject;
 if (not assigned(Options)) or (TPasJSON.GetString(Options.Properties['rope_type'],'default')<>'default') then begin
  raise EConvertError.Create('Unsupported LFM3 rotary parameters for '+aKind);
 end;
 Base:=TPasJSON.GetNumber(Options.Properties['rope_theta']);
 Fraction:=TPasJSON.GetNumber(Options.Properties['partial_rotary_factor'],1.0);
 if (Base<=0.0) or ((Fraction<=0.0) or (Fraction>1.0)) then begin
  raise EConvertError.Create('Invalid LFM3 rotary frequency base or fraction');
 end;

 // HF masks the trailing pairs, while GGUF supplies a divisor of 1e30 for the same pairs.
 Divisors:=nil;
 if (fWeights.GGUF and (aKind='full_attention')) and fWeights.Has('rope_freqs.weight') then begin
  Divisors:=fWeights.Read('rope_freqs.weight');
  RequireSize(Divisors,fHeadWidth div 2,'rotary divisors');
 end;

 result:=nil;
 SetLength(result,fHeadWidth div 2);
 Pairs:=trunc(fHeadWidth*Fraction) div 2;
 for Pair:=0 to length(result)-1 do begin
  if Pair>=Pairs then begin
   result[Pair]:=0.0;
  end else begin
   result[Pair]:=power(Base,(-2.0*Pair)/fHeadWidth);
   if length(Divisors)>0 then begin
    if Divisors[Pair]<=0.0 then begin
     raise EConvertError.Create('Invalid LFM3 rotary divisor');
    end;
    result[Pair]:=result[Pair]/Divisors[Pair];
   end;
  end;
 end;

end;

procedure TPasLLMLFM3Decoder.LoadLayer(var aLayer:TPasLLMLFM3Layer);
var Norm:TPasLLMFloatDynamicArray;

 function Vector(const aHF,aGG:string;const aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
 begin
  result:=fWeights.Read(aLayer.Prefix+Name(aHF,aGG));
  RequireSize(result,aCount,aHF);
 end;

begin

 // The several small vectors of a block remain resident across tokens and resets.
 aLayer.FFNNorm:=Vector('ffn_norm.weight','ffn_norm.weight',fWidth);
 if fSandwich then begin
  aLayer.PostOperatorNorm:=Vector('post_operator_norm.weight','post_attention_norm.weight',fWidth);
  aLayer.PostFFNNorm:=Vector('post_ffn_norm.weight','post_ffw_norm.weight',fWidth);
 end;

 if aLayer.Kind=TPasLLMLFM3LayerKind.Convolution then begin
  aLayer.Filter:=Vector('conv.conv.weight','shortconv.conv.weight',fWidth*fKernel);
  if fUseConvBias then begin
   aLayer.InputBias:=Vector('conv.in_proj.bias','shortconv.in_proj.bias',3*fWidth);
   aLayer.ConvBias:=Vector('conv.conv.bias','shortconv.conv.bias',fWidth);
   aLayer.OutputBias:=Vector('conv.out_proj.bias','shortconv.out_proj.bias',fWidth);
  end;
 end else begin
  aLayer.QueryNorm:=Vector('self_attn.q_norm.weight','attn_q_norm.weight',fHeadWidth);
  aLayer.KeyNorm:=Vector('self_attn.k_norm.weight','attn_k_norm.weight',fHeadWidth);
 end;

 // Publish the loaded marker after every dependent vector was verified.
 Norm:=Vector('operator_norm.weight','attn_norm.weight',fWidth);
 aLayer.OperatorNorm:=Norm;

end;

procedure TPasLLMLFM3Decoder.Normalize(var aData:TPasLLMFloatDynamicArray;const aWeight:TPasLLMFloatDynamicArray);
var Offset,Column,Width:TPasLLMInt32;
    Mean:TPasLLMDouble;
    Factor:TPasLLMFloat;
    Value:PPasLLMFloat;
begin

 Width:=length(aWeight);
 if (Width=0) or ((length(aData) mod Width)<>0) then begin
  raise EConvertError.Create('Invalid LFM3 RMS groups');
 end;
 Offset:=0;
 while Offset<length(aData) do begin

  // Each query/key head has its own RMS, all heads share the learned feature weights.
  Mean:=0.0;
  for Column:=0 to Width-1 do begin
   Mean:=Mean+sqr(TPasLLMDouble(aData[Offset+Column]));
  end;
  Factor:=1.0/sqrt((Mean/Width)+fEpsilon);

  for Column:=0 to Width-1 do begin
   Value:=@aData[Offset+Column];
   Value^:=(Value^*Factor)*aWeight[Column];
  end;
  inc(Offset,Width);

 end;

end;

function TPasLLMLFM3Decoder.NormalizedInput(const aLayer:TPasLLMLFM3Layer;
                                          const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
begin
 result:=copy(aInput);
 Normalize(result,aLayer.OperatorNorm);
end;

// Append one gated signal and sample its causal depthwise convolution.
function TPasLLMLFM3Decoder.FilterRow(var aLayer:TPasLLMLFM3Layer;var aProjected:TPasLLMFloatDynamicArray;
                                     const aSlot:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Column,Tap,Slot:TPasLLMInt32;
    Sum:TPasLLMFloat;
begin

 if fUseConvBias then begin
  Add(aProjected,aLayer.InputBias);
 end;
 for Column:=0 to fWidth-1 do begin
  aLayer.History[(aSlot*fWidth)+Column]:=aProjected[Column]*aProjected[(2*fWidth)+Column];
 end;

 // Tap zero multiplies the oldest row. Unwritten slots provide the left zero padding.
 result:=nil;
 SetLength(result,fWidth);
 for Column:=0 to fWidth-1 do begin
  Sum:=0.0;
  Slot:=aSlot;
  for Tap:=0 to fKernel-1 do begin
   inc(Slot);
   if Slot=fKernel then begin
    Slot:=0;
   end;
   Sum:=Sum+(aLayer.History[(Slot*fWidth)+Column]*aLayer.Filter[(Column*fKernel)+Tap]);
  end;
  if fUseConvBias then begin
   Sum:=Sum+aLayer.ConvBias[Column];
  end;
  result[Column]:=Sum*aProjected[fWidth+Column];
 end;

end;

function TPasLLMLFM3Decoder.Convolve(var aLayer:TPasLLMLFM3Layer;const aInput:TPasLLMFloatDynamicArray;
                                    out aComplete:boolean):TPasLLMFloatDynamicArray;
var Projected,Filtered:TPasLLMFloatDynamicArray;
    InputName,OutputName:string;
    Current:TPasLLMInt32;

 // The input projection packs the pre-convolution gate B, the post-convolution gate C and the signal x.
 procedure ProjectInput;
 begin
  if not assigned(Projected) then begin
   Projected:=fWeights.Linear(InputName,NormalizedInput(aLayer,aInput));
   RequireSize(Projected,3*fWidth,'convolution input projection');
  end;
 end;

 function DeviceConvolution(out aOutput:TPasLLMFloatDynamicArray):boolean;
 var GPU:TPasLLMBackendGPU;
     Context:TPasLLMGPUContext;
     Matrices:TPasLLMLFM3Matrices;
     Input,Raw,Filter,History,Output,InputBias,ConvBias:TPasLLMGPUBuffer;
     Source,Target:TPasLLMGPUBuffer;
     Block:TPasLLMLFM3DeviceBlock;
     Resident,Joined:boolean;
 begin

  result:=false;
  GPU:=fWeights.DeviceForLayer(aLayer.Prefix);
  if not assigned(GPU) then begin
   exit;
  end;
  Context:=GPU.GPUContext;
  if (TPasLLMUInt64(max(length(aLayer.History),3*fWidth))*SizeOf(TPasLLMFloat))>Context.MaximumStorageBufferRange then begin
   exit;
  end;

  // Cold and streaming projections also populate the packed matrix cache when its budget permits.
  Resident:=Matrices.Resolve(self,aLayer);
  if not Resident then begin
   ProjectInput;
  end;

  Context.Lock.Acquire;
  try

   // Reserve all temporary storage before advancing the mutable history.
   if not fWeights.TryPrepareReadback(Context,fWidth) then begin
    exit;
   end;
   if Resident then begin
    Raw:=fWeights.Scratch(Context,0,3*fWidth,true);
    Output:=fWeights.Scratch(Context,1,fWidth,true);
   end else begin
    Input:=fWeights.UploadVector(Context,0,Projected,true);
    Raw:=Input;
    Output:=fWeights.VectorOutput;
   end;
   if (not assigned(Raw)) or (not assigned(Output)) then begin
    exit;
   end;

   // The unbiased shader skips both bias bindings. Reuse the read-only filter buffer for them.
   Filter:=fWeights.StateBuffer(Context,aLayer.Filter,false);
   if not assigned(Filter) then begin
    exit;
   end;
   if fUseConvBias then begin
    InputBias:=fWeights.StateBuffer(Context,aLayer.InputBias,false);
    ConvBias:=fWeights.StateBuffer(Context,aLayer.ConvBias,false);
    if (not assigned(InputBias)) or (not assigned(ConvBias)) then begin
     exit;
    end;
   end else begin
    InputBias:=Filter;
    ConvBias:=Filter;
   end;
   History:=fWeights.StateBuffer(Context,aLayer.History);
   if not assigned(History) then begin
    exit;
   end;

   // A complete layer uploads the original residual. Separate projections take a normalized copy.
   Joined:=Resident and Block.Prepare(self,GPU,aLayer);
   if Resident then begin
    if Joined then begin
     Input:=fWeights.UploadVector(Context,0,aInput,true);
    end else begin
     Input:=fWeights.UploadVector(Context,0,NormalizedInput(aLayer,aInput),true);
    end;
    if not assigned(Input) then begin
     exit;
    end;
   end;
   Source:=Input;
   Target:=fWeights.VectorOutput;

   // Both packed projections consume device-local intermediates in the same submission.
   GPU.BeginKernelBatch;
   try
    if Joined then begin
     Block.BeginOperator(Input,Source,Target);
    end;
    Matrices.RecordConvolution(self,GPU,Source,Target,Raw,Output,Filter,History,InputBias,ConvBias,Current,Resident);
    if Joined then begin
     Block.Finish(Input,fWeights.VectorOutput);
    end;
   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);

   SetLength(aOutput,fWidth);
   Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aOutput),fWidth*SizeOf(TPasLLMFloat));
   if Resident then begin
    fWeights.CountResident(Matrices.Tiles);
   end;
   if Joined then begin
    fWeights.CountResident(Block.Tiles);
    aComplete:=true;
   end;

  finally
   Context.Lock.Release;
  end;

  if not Resident then begin
   aOutput:=fWeights.Linear(OutputName,aOutput);
  end;
  result:=true;

 end;

begin

 // Each channel advances through its own samples at the same physical ring position.
 aComplete:=false;
 InputName:=aLayer.Prefix+Name('conv.in_proj.weight','shortconv.in_proj.weight');
 OutputName:=aLayer.Prefix+Name('conv.out_proj.weight','shortconv.out_proj.weight');
 Projected:=nil;
 if length(aLayer.History)=0 then begin
  SetLength(aLayer.History,fWidth*fKernel);
 end;
 Current:=fPosition mod fKernel;

 if not DeviceConvolution(result) then begin

  // Recover the live ring before a host step writes the current sample.
  fWeights.ReleaseState(aLayer.History,true);
  ProjectInput;
  Filtered:=FilterRow(aLayer,Projected,Current);
  result:=fWeights.Linear(OutputName,Filtered);

 end;

 if fUseConvBias then begin
  Add(result,aLayer.OutputBias);
 end;

end;

// The two halves are always head_dim/2 apart, even when only a prefix of each half rotates.
procedure Rotate(var aHeads:TPasLLMFloatDynamicArray;const aFrequencies:TPasLLMFloatDynamicArray;
                 const aPosition,aWidth:TPasLLMInt32);
var Pair,Offset:TPasLLMInt32;
    Phase,Sine,Cosine,Left,Right:TPasLLMFloat;
begin

 for Pair:=0 to length(aFrequencies)-1 do begin
  Phase:=aPosition*aFrequencies[Pair];
  Sine:=sin(Phase);
  Cosine:=cos(Phase);

  Offset:=Pair;
  while Offset<length(aHeads) do begin
   Left:=aHeads[Offset];
   Right:=aHeads[Offset+length(aFrequencies)];
   aHeads[Offset]:=(Left*Cosine)-(Right*Sine);
   aHeads[Offset+length(aFrequencies)]:=(Right*Cosine)+(Left*Sine);
   inc(Offset,aWidth);
  end;
 end;

end;

function TPasLLMLFM3Decoder.PrepareKV(var aLayer:TPasLLMLFM3Layer;const aKVWidth,aPosition:TPasLLMInt32;
                                     out aRows,aSlot:TPasLLMInt32;const aOnHost:boolean):boolean;
var GPU:TPasLLMBackendGPU;
    Capacity,Used:TPasLLMInt32;
begin

 // Ring slots contain the entire visible window. The order of matching key/value pairs is immaterial.
 result:=true;
 aRows:=aPosition+1;
 aSlot:=aPosition;
 if aLayer.Kind=TPasLLMLFM3LayerKind.SlidingAttention then begin
  aRows:=min(aRows,fWindow);
  aSlot:=aSlot mod fWindow;
 end;
 if length(aLayer.Keys)>=(TPasLLMInt64(aRows)*aKVWidth) then begin
  exit;
 end;

 Capacity:=min(TPasLLMInt64(fContext),max(TPasLLMInt64(aRows),2*(TPasLLMInt64(length(aLayer.Keys)) div aKVWidth)));
 if aLayer.Kind=TPasLLMLFM3LayerKind.SlidingAttention then begin
  Capacity:=min(Capacity,fWindow);
 end;
 Capacity:=CheckedCount(TPasLLMInt64(Capacity)*aKVWidth);
 GPU:=fWeights.DeviceForLayer(aLayer.Prefix);
 Used:=min(TPasLLMInt64(fPosition)*aKVWidth,length(aLayer.Keys));
 if (not aOnHost) and (Used>0) and assigned(GPU) then begin
  if fWeights.TryGrowKV(GPU,aLayer.Keys,aLayer.Values,Capacity,Used) then begin
   exit;
  end;
  result:=false;
 end;

 // Preserve the live prefix for the ordinary layer if growth on the device failed.
 fWeights.ReleaseState(aLayer.Keys,true);
 fWeights.ReleaseState(aLayer.Values,true);
 SetLength(aLayer.Keys,Capacity);
 SetLength(aLayer.Values,Capacity);

end;

procedure TPasLLMLFM3Decoder.WriteRotaryTable(const aLayer:TPasLLMLFM3Layer;const aRoPE,aOffset:TPasLLMInt32;
                                             var aTable:TPasLLMFloatDynamicArray);
var Rotary:TPasLLMFloatDynamicArray;
    Pair,Offset:TPasLLMInt32;
    Phase:TPasLLMFloat;
begin

 if aLayer.Kind=TPasLLMLFM3LayerKind.SlidingAttention then begin
  Rotary:=fSlidingFrequencies;
 end else begin
  Rotary:=fFullFrequencies;
 end;

 // Use the supplied rotary position independently of the physical ring slot.
 for Pair:=0 to length(Rotary)-1 do begin
  Phase:=aRoPE*Rotary[Pair];
  Offset:=aOffset+(Pair*2);
  aTable[Offset]:=sin(Phase);
  aTable[Offset+1]:=cos(Phase);
 end;
 Move(aLayer.QueryNorm[0],aTable[aOffset+fHeadWidth],fHeadWidth*SizeOf(TPasLLMFloat));
 Move(aLayer.KeyNorm[0],aTable[aOffset+(2*fHeadWidth)],fHeadWidth*SizeOf(TPasLLMFloat));

end;

function TPasLLMLFM3Decoder.AttentionRow(var aLayer:TPasLLMLFM3Layer;var aQuery,aKey:TPasLLMFloatDynamicArray;
                                        const aValue,aGate:TPasLLMFloatDynamicArray;const aRoPE,aRows,aSlot:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Head,Column,KVWidth:TPasLLMInt32;
    Rotary:TPasLLMFloatDynamicArray;
    Factor:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 // Normalize before rotation and preserve independent phase scales for global and sliding attention.
 if aLayer.Kind=TPasLLMLFM3LayerKind.SlidingAttention then begin
  Rotary:=fSlidingFrequencies;
 end else begin
  Rotary:=fFullFrequencies;
 end;
 Normalize(aQuery,aLayer.QueryNorm);
 Normalize(aKey,aLayer.KeyNorm);
 Rotate(aQuery,Rotary,aRoPE,fHeadWidth);
 Rotate(aKey,Rotary,aRoPE,fHeadWidth);
 KVWidth:=fKVHeads*fHeadWidth;
 Move(aKey[0],aLayer.Keys[aSlot*KVWidth],KVWidth*SizeOf(TPasLLMFloat));
 Move(aValue[0],aLayer.Values[aSlot*KVWidth],KVWidth*SizeOf(TPasLLMFloat));
 result:=fWeights.HostAttention(aQuery,aLayer.Keys,aLayer.Values,fHeads*fHeadWidth,KVWidth,fHeadWidth,aRows-1);

 // One scalar gate per query head precedes the output projection.
 for Head:=0 to fHeads-1 do begin
  Factor:=Sigmoid(aGate[Head]);
  for Column:=0 to fHeadWidth-1 do begin
   Target:=@result[(Head*fHeadWidth)+Column];
   Target^:=Target^*Factor;
  end;
 end;

end;

function TPasLLMLFM3Decoder.Attend(var aLayer:TPasLLMLFM3Layer;const aInput:TPasLLMFloatDynamicArray;
                                  const aRoPE:TPasLLMInt32;out aComplete:boolean):TPasLLMFloatDynamicArray;
var Query,Key,Value,Gate,Output:TPasLLMFloatDynamicArray;
    QueryName,KeyName,ValueName,GateName,OutputName:string;
    GPU:TPasLLMBackendGPU;
    Rows,Slot,Width,KVWidth:TPasLLMInt32;

 procedure ProjectInputs;
 var Normalized:TPasLLMFloatDynamicArray;
 begin

  if not assigned(Query) then begin
   Normalized:=NormalizedInput(aLayer,aInput);
   fWeights.LinearQKV(QueryName,KeyName,ValueName,Normalized,fWidth,Query,Key,Value);
   Gate:=fWeights.Linear(GateName,Normalized);

   RequireSize(Query,Width,'attention query');
   RequireSize(Key,KVWidth,'attention key');
   RequireSize(Value,KVWidth,'attention value');
   RequireSize(Gate,fHeads,'attention output gate');
  end;

 end;

 function DeviceAttention(out aOutput:TPasLLMFloatDynamicArray):boolean;
 var Context:TPasLLMGPUContext;
     Matrices:TPasLLMLFM3Matrices;
     Input,Raw,Queries,Attended,Keys,Values:TPasLLMGPUBuffer;
     Params,Normalized:TPasLLMFloatDynamicArray;
     Block:TPasLLMLFM3DeviceBlock;
     Source,Destination:TPasLLMGPUBuffer;
     Needed:TPasLLMInt64;
     KeyStart,ValueStart,TableStart,OutputWidth:TPasLLMInt32;
     Resident,Joined:boolean;
 begin

  result:=false;
  if (not assigned(GPU)) or (fHeadWidth>512) or ((TPasLLMInt64(fHeads)+fKVHeads)>65535) then begin
   exit;
  end;
  Context:=GPU.GPUContext;
  Needed:=max(TPasLLMInt64(fWidth),(TPasLLMInt64(Width)+fHeads)+(2*TPasLLMInt64(KVWidth)))+(3*fHeadWidth);
  Needed:=max(Needed,2*TPasLLMInt64(Width));
  if (Needed>high(TPasLLMInt32)) or (Needed>(high(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) or
     ((TPasLLMUInt64(max(Needed,length(aLayer.Keys)))*SizeOf(TPasLLMFloat))>Context.MaximumStorageBufferRange) then begin
   exit;
  end;

  // The packed path records the four input projections and the output projection in the attention submission.
  Resident:=Matrices.Resolve(self,aLayer);

  // Streaming and HF projections upload Q, the scalar gates, K and V in the same order as the packed path.
  KeyStart:=Width+fHeads;
  ValueStart:=KeyStart+KVWidth;
  if Resident then begin
   TableStart:=fWidth;
   OutputWidth:=fWidth;
  end else begin
   ProjectInputs;
   TableStart:=ValueStart+KVWidth;
   OutputWidth:=Width;
  end;
  SetLength(Params,TableStart+(3*fHeadWidth));
  if not Resident then begin
   Move(Query[0],Params[0],Width*SizeOf(TPasLLMFloat));
   Move(Gate[0],Params[Width],fHeads*SizeOf(TPasLLMFloat));
   Move(Key[0],Params[KeyStart],KVWidth*SizeOf(TPasLLMFloat));
   Move(Value[0],Params[ValueStart],KVWidth*SizeOf(TPasLLMFloat));
  end;

  // Use the supplied rotary position independently of the physical ring slot.
  WriteRotaryTable(aLayer,aRoPE,TableStart,Params);

  Context.Lock.Acquire;
  try

   // Reserve every buffer before recording a write to either cache.
   if not fWeights.TryPrepareReadback(Context,OutputWidth) then begin
    exit;
   end;
   Queries:=fWeights.Scratch(Context,2,2*Width,true);
   if not assigned(Queries) then begin
    exit;
   end;
   if Resident then begin
    Raw:=fWeights.Scratch(Context,0,ValueStart,true);
    Attended:=fWeights.Scratch(Context,1,Width,true);
    if (not assigned(Raw)) or (not assigned(Attended)) then begin
     exit;
    end;
   end else begin
    Attended:=fWeights.VectorOutput;
   end;
   Keys:=fWeights.StateBuffer(Context,aLayer.Keys);
   Values:=fWeights.StateBuffer(Context,aLayer.Values);
   if (not assigned(Keys)) or (not assigned(Values)) then begin
    exit;
   end;

   // The upload carries the raw or normalized residual followed by the same rotary table.
   Joined:=Resident and Block.Prepare(self,GPU,aLayer);
   if Resident then begin
    if Joined then begin
     Move(aInput[0],Params[0],fWidth*SizeOf(TPasLLMFloat));
    end else begin
     Normalized:=NormalizedInput(aLayer,aInput);
     Move(Normalized[0],Params[0],fWidth*SizeOf(TPasLLMFloat));
    end;
   end;
   Input:=fWeights.UploadVector(Context,0,Params,true);
   if not assigned(Input) then begin
    exit;
   end;
   if not Resident then begin
    Raw:=Input;
   end;
   Source:=Input;
   Destination:=fWeights.VectorOutput;
   Matrices.Partials:=fWeights.AttentionTiles(Context,Rows,fHeadWidth,fHeads);

   GPU.BeginKernelBatch;
   try

    if Joined then begin
     Block.BeginOperator(Input,Source,Destination);
    end;
    Matrices.RecordAttention(self,GPU,Source,Destination,Raw,Input,Queries,Keys,Values,Attended,Rows,Slot,TableStart,Resident);
    if Joined then begin
     Block.Finish(Input,fWeights.VectorOutput);
    end;

   except
    GPU.EndKernelBatch(false);
    raise;
   end;
   GPU.EndKernelBatch(true);

   SetLength(aOutput,OutputWidth);
   Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aOutput),OutputWidth*SizeOf(TPasLLMFloat));
   if Resident then begin
    fWeights.CountResident(Matrices.Tiles);
   end;
   if Joined then begin
    fWeights.CountResident(Block.Tiles);
    aComplete:=true;
   end;

  finally
   Context.Lock.Release;
  end;

  if not Resident then begin
   aOutput:=fWeights.Linear(OutputName,aOutput);
  end;
  result:=true;

 end;

begin

 aComplete:=false;
 QueryName:=aLayer.Prefix+Name('self_attn.q_proj.weight','attn_q.weight');
 KeyName:=aLayer.Prefix+Name('self_attn.k_proj.weight','attn_k.weight');
 ValueName:=aLayer.Prefix+Name('self_attn.v_proj.weight','attn_v.weight');
 GateName:=aLayer.Prefix+Name('self_attn.gate_proj.weight','attn_gate.weight');
 OutputName:=aLayer.Prefix+Name('self_attn.o_proj.weight','attn_output.weight');
 GPU:=fWeights.DeviceForLayer(aLayer.Prefix);
 Width:=fHeads*fHeadWidth;
 KVWidth:=fKVHeads*fHeadWidth;
 Query:=nil;
 Key:=nil;
 Value:=nil;
 Gate:=nil;

 PrepareKV(aLayer,KVWidth,fPosition,Rows,Slot);

 if DeviceAttention(result) then begin
  exit;
 end;

 // Restore the physical prefix or ring before the host updates the current pair.
 fWeights.ReleaseState(aLayer.Keys,true);
 fWeights.ReleaseState(aLayer.Values,true);
 ProjectInputs;
 Output:=AttentionRow(aLayer,Query,Key,Value,Gate,aRoPE,Rows,Slot);
 result:=fWeights.Linear(OutputName,Output);

end;

function TPasLLMLFM3Decoder.ProjectFFN(const aLayer:TPasLLMLFM3Layer;
                                      const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Gate,Up:TPasLLMFloatDynamicArray;
    GateName,UpName,DownName:string;
begin

 // Run the two input projections, SwiGLU and output projection together once their GGUF weights are resident.
 GateName:=aLayer.Prefix+Name('feed_forward.w1.weight','ffn_gate.weight');
 UpName:=aLayer.Prefix+Name('feed_forward.w3.weight','ffn_up.weight');
 DownName:=aLayer.Prefix+Name('feed_forward.w2.weight','ffn_down.weight');
 if fWeights.GGUF and fWeights.TryGatedMLP(GateName,UpName,DownName,aInput,result) then begin
  exit;
 end;

 // Individual projections also populate the device cache on its first visit.
 fWeights.LinearPair(GateName,UpName,aInput,fWidth,Gate,Up);
 RequireSize(Up,length(Gate),'feed-forward gate');
 fWeights.Activate(pointer(Gate),length(Gate),TPasLLMActivation.SwiGLU,0.0,nil,pointer(Up));

 result:=fWeights.Linear(DownName,Gate);

end;

function TPasLLMLFM3Decoder.DeviceLayers(const aFirst,aRoPE:TPasLLMInt32;var aHidden:TPasLLMFloatDynamicArray;
                                        out aNextAttempt:TPasLLMInt32):TPasLLMInt32;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Layers:TPasLLMLFM3PreparedLayers;
    Item:PPasLLMLFM3PreparedLayer;
    Layer:PPasLLMLFM3Layer;
    Params:TPasLLMFloatDynamicArray;
    Raw,Output,Queries,Residual,Branch,GateValues,UpValues,State,Input,Source,Target,Row,Destination,Partials:TPasLLMGPUBuffer;
    Count,Index,Width,KVWidth,FFNWidth,Offset,Tiles:TPasLLMInt32;
    RawCount,OutputCount,QueryCount,ParamCount:TPasLLMInt64;
    MaxBytes:TPasLLMUInt64;
begin

 // The first visits load and check each layer through the regular path.
 result:=0;
 aNextAttempt:=aFirst+1;
 if (not fWeights.GGUF) or (aNextAttempt>=length(fLayers)) or
    (not assigned(fLayers[aFirst].BlockNorms)) or (not assigned(fLayers[aNextAttempt].BlockNorms)) then begin
  exit;
 end;
 GPU:=fWeights.DeviceForLayer(fLayers[aFirst].Prefix);
 if (not assigned(GPU)) or (fWeights.DeviceForLayer(fLayers[aNextAttempt].Prefix)<>GPU) then begin
  exit;
 end;
 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try

  // Find a contiguous resident run. Size the shared workspace for its largest projection before recording.
  SetLength(Layers,length(fLayers)-aFirst);
  Width:=fHeads*fHeadWidth;
  KVWidth:=fKVHeads*fHeadWidth;
  RawCount:=0;
  OutputCount:=0;
  QueryCount:=0;
  ParamCount:=fWidth;
  FFNWidth:=0;
  Count:=0;
  for Index:=aFirst to length(fLayers)-1 do begin
   Layer:=@fLayers[Index];
   Item:=@Layers[Count];
   if (not assigned(Layer^.BlockNorms)) or (fWeights.DeviceForLayer(Layer^.Prefix)<>GPU) or
      (not Item^.Matrices.Resolve(self,Layer^)) or (not Item^.Block.Prepare(self,GPU,Layer^,true)) then begin
    break;
   end;
   if Layer^.Kind=TPasLLMLFM3LayerKind.Convolution then begin
    RawCount:=max(RawCount,3*TPasLLMInt64(fWidth));
    OutputCount:=max(OutputCount,TPasLLMInt64(fWidth));
   end else begin
    if (fHeadWidth>512) or ((TPasLLMInt64(fHeads)+fKVHeads)>65535) then begin
     break;
    end;
    RawCount:=max(RawCount,(TPasLLMInt64(Width)+fHeads)+KVWidth);
    OutputCount:=max(OutputCount,TPasLLMInt64(Width));
    QueryCount:=2*TPasLLMInt64(Width);
    inc(ParamCount,3*TPasLLMInt64(fHeadWidth));
   end;
   FFNWidth:=max(FFNWidth,Item^.Block.Gate.Rows);
   inc(Count);
  end;
  if Count<2 then begin
   exit;
  end;
  aNextAttempt:=aFirst+Count;
  MaxBytes:=min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange);
  if (max(max(RawCount,QueryCount),ParamCount)>high(TPasLLMInt32)) or
     ((TPasLLMUInt64(max(max(RawCount,QueryCount),ParamCount))*SizeOf(TPasLLMFloat))>MaxBytes) then begin
   exit;
  end;

  // Reserve independent operator, feedforward and inter-layer vectors.
  Raw:=fWeights.Scratch(Context,0,RawCount,true);
  Output:=fWeights.Scratch(Context,1,OutputCount,true);
  Queries:=nil;
  if QueryCount>0 then begin
   Queries:=fWeights.Scratch(Context,2,QueryCount,true);
   if not assigned(Queries) then begin
    exit;
   end;
  end;
  Residual:=fWeights.Scratch(Context,3,fWidth,true);
  Branch:=fWeights.Scratch(Context,4,fWidth,true);
  GateValues:=fWeights.Scratch(Context,5,FFNWidth,true);
  UpValues:=fWeights.Scratch(Context,6,FFNWidth,true);
  State:=fWeights.Scratch(Context,7,fWidth,true);
  if (not assigned(Raw)) or (not assigned(Output)) or (not assigned(Residual)) or (not assigned(Branch)) or
     (not assigned(GateValues)) or (not assigned(UpValues)) or (not assigned(State)) or
     (not fWeights.TryPrepareReadback(Context,fWidth)) then begin
   exit;
  end;

  // Prepare every recurrent buffer and rotary table without consuming the token in any layer.
  SetLength(Params,ParamCount);
  Move(aHidden[0],Params[0],fWidth*SizeOf(TPasLLMFloat));
  Offset:=fWidth;
  Tiles:=0;
  for Index:=0 to Count-1 do begin
   Layer:=@fLayers[aFirst+Index];
   Item:=@Layers[Index];
   Item^.Block.Residual:=Residual;
   Item^.Block.Branch:=Branch;
   Item^.Block.GateValues:=GateValues;
   Item^.Block.UpValues:=UpValues;
   inc(Tiles,Item^.Matrices.Tiles+Item^.Block.Tiles);

   if Layer^.Kind=TPasLLMLFM3LayerKind.Convolution then begin
    if not assigned(Layer^.History) then begin
     SetLength(Layer^.History,fWidth*fKernel);
    end;
    if (TPasLLMUInt64(length(Layer^.History))*SizeOf(TPasLLMFloat))>MaxBytes then begin
     exit;
    end;
    Item^.Filter:=fWeights.StateBuffer(Context,Layer^.Filter,false);
    Item^.History:=fWeights.StateBuffer(Context,Layer^.History);
    if (not assigned(Item^.Filter)) or (not assigned(Item^.History)) then begin
     exit;
    end;
    Item^.Slot:=fPosition mod fKernel;
   end else begin
    if not PrepareKV(Layer^,KVWidth,fPosition,Item^.Rows,Item^.Slot) then begin
     exit;
    end;
    if (TPasLLMUInt64(length(Layer^.Keys))*SizeOf(TPasLLMFloat))>MaxBytes then begin
     exit;
    end;
    Item^.Keys:=fWeights.StateBuffer(Context,Layer^.Keys);
    Item^.Values:=fWeights.StateBuffer(Context,Layer^.Values);
    if (not assigned(Item^.Keys)) or (not assigned(Item^.Values)) then begin
     exit;
    end;
    Item^.TableStart:=Offset;
    WriteRotaryTable(Layer^,aRoPE,Offset,Params);
    inc(Offset,3*fHeadWidth);
   end;
  end;
  Input:=fWeights.UploadVector(Context,1,Params,true);
  if not assigned(Input) then begin
   exit;
  end;

  // Each layer consumes the preceding residual. Only the last one writes a host-visible row.
  Partials:=fWeights.AttentionTiles(Context,fPosition+1,fHeadWidth,fHeads);
  Row:=Input;
  GPU.BeginKernelBatch;
  try
   for Index:=0 to Count-1 do begin
    Item:=@Layers[Index];
    Item^.Block.BeginOperator(Row,Source,Target);
    if assigned(Item^.History) then begin
     Item^.Matrices.RecordConvolution(self,GPU,Source,Target,Raw,Output,Item^.Filter,Item^.History,
                                      Item^.Filter,Item^.Filter,Item^.Slot,true);
    end else begin
     Item^.Matrices.Partials:=Partials;
     Item^.Matrices.RecordAttention(self,GPU,Source,Target,Raw,Input,Queries,Item^.Keys,Item^.Values,
                                    Output,Item^.Rows,Item^.Slot,Item^.TableStart,true);
    end;
    if Index=(Count-1) then begin
     Destination:=fWeights.VectorOutput;
    end else begin
     Destination:=State;
    end;
    Item^.Block.Finish(Row,Destination);
    Row:=Destination;
   end;
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);
  Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aHidden),fWidth*SizeOf(TPasLLMFloat));
  fWeights.CountResident(Tiles);
  result:=Count;

 finally
  Context.Lock.Release;
 end;

end;

procedure TPasLLMLFM3Decoder.Reset;
var Index:TPasLLMInt32;
    Layer:PPasLLMLFM3Layer;
begin

 for Index:=0 to length(fLayers)-1 do begin
  Layer:=@fLayers[Index];
  fWeights.ReleaseState(Layer^.Keys);
  fWeights.ReleaseState(Layer^.Values);
  fWeights.ReleaseState(Layer^.History);
  Layer^.History:=nil;
  Layer^.Keys:=nil;
  Layer^.Values:=nil;
 end;
 fPosition:=0;

end;

function TPasLLMLFM3Decoder.CachedPositions:TPasLLMInt32;
begin
 result:=fPosition;
end;

// The ring of every short convolution and the visible rows of every sliding attention ring, full attention keeps only
// its key/value rows.
function TPasLLMLFM3Decoder.StatesAt(const aFirst,aLast,aPosition:TPasLLMInt32):TPasLLMLanguageStates;
var Index,Count:TPasLLMInt32;
    Visible:TPasLLMSizeInt;
    Layer:PPasLLMLFM3Layer;
begin

 Count:=0;
 for Index:=aFirst to aLast do begin
  case fLayers[Index].Kind of
   TPasLLMLFM3LayerKind.Convolution:begin
    inc(Count);
   end;
   TPasLLMLFM3LayerKind.SlidingAttention:begin
    inc(Count,2);
   end;
   else begin
   end;
  end;
 end;

 result:=nil;
 SetLength(result,Count);
 Count:=0;
 Visible:=(TPasLLMSizeInt(min(aPosition,fWindow))*fKVHeads)*fHeadWidth;
 for Index:=aFirst to aLast do begin
  Layer:=@fLayers[Index];
  case Layer^.Kind of
   TPasLLMLFM3LayerKind.Convolution:begin
    result[Count].Values:=Layer^.History;
    result[Count].Count:=length(Layer^.History);
    inc(Count);
   end;
   TPasLLMLFM3LayerKind.SlidingAttention:begin
    result[Count].Values:=Layer^.Keys;
    result[Count].Count:=min(Visible,length(Layer^.Keys));
    result[Count+1].Values:=Layer^.Values;
    result[Count+1].Count:=min(Visible,length(Layer^.Values));
    inc(Count,2);
   end;
   else begin
   end;
  end;
 end;

end;

function TPasLLMLFM3Decoder.LayerStates(const aLayer:TPasLLMInt32):TPasLLMLanguageStates;
begin
 result:=StatesAt(aLayer,aLayer,fPosition);
end;

function TPasLLMLFM3Decoder.MutableStates:TPasLLMLanguageStates;
begin
 result:=StatesAt(0,length(fLayers)-1,fPosition);
end;

procedure TPasLLMLFM3Decoder.Truncate(const aPosition:TPasLLMInt32);
begin
 if (aPosition<0) or (aPosition>fPosition) then begin
  raise ERangeError.Create('LFM3 decoder cannot extend its cached prefix');
 end;
 fPosition:=aPosition;
end;

procedure TPasLLMLFM3Decoder.Step(const aToken,aPosition:TPasLLMInt32;const aRoPE:TPasLLMLanguagePosition;
                                  const aEmbedding:TPasLLMFloatDynamicArray;out aHidden:TPasLLMFloatDynamicArray);
var Index,NextAttempt,Chained:TPasLLMInt32;
    Layer:PPasLLMLFM3Layer;
    Input,Branch:TPasLLMFloatDynamicArray;
    Complete:boolean;
begin

 if ((aPosition<>fPosition) or (fPosition>=fContext)) or ((aToken<0) or (aToken>=fVocab)) then begin
  raise EArgumentException.Create('Invalid LFM3 token or context position');
 end;
 if length(aEmbedding)>0 then begin
  aHidden:=copy(aEmbedding);
 end else begin
  aHidden:=fWeights.Slice(fEmbedding,TPasLLMInt64(aToken)*fWidth,fWidth);
 end;
 RequireSize(aHidden,fWidth,'input embedding');

 try
  Index:=0;
  NextAttempt:=0;
  while Index<length(fLayers) do begin

   // A failed reservation leaves every layer in the run ready for its ordinary single step.
   if Index>=NextAttempt then begin
    Chained:=DeviceLayers(Index,aRoPE[0],aHidden,NextAttempt);
    if Chained>0 then begin
     inc(Index,Chained);
     continue;
    end;
   end;

   Layer:=@fLayers[Index];
   inc(Index);
   if length(Layer^.OperatorNorm)=0 then begin
    LoadLayer(Layer^);
   end;

   // Both residual branches normalize their input and, in the released model, their output.
   if Layer^.Kind=TPasLLMLFM3LayerKind.Convolution then begin
    Branch:=Convolve(Layer^,aHidden,Complete);
   end else begin
    Branch:=Attend(Layer^,aHidden,aRoPE[0],Complete);
   end;
   if Complete then begin
    aHidden:=Branch;
    continue;
   end;

   // A partial layer returns its operator output for the host residual and the ordinary feedforward path.
   if fSandwich then begin
    Normalize(Branch,Layer^.PostOperatorNorm);
   end;
   Add(aHidden,Branch);

   Input:=copy(aHidden);
   Normalize(Input,Layer^.FFNNorm);
   Branch:=ProjectFFN(Layer^,Input);
   if fSandwich then begin
    Normalize(Branch,Layer^.PostFFNNorm);
   end;
   Add(aHidden,Branch);

  end;

  Normalize(aHidden,fFinalNorm);
  inc(fPosition);
 except
  // A partial step may have advanced either a ring or a full KV cache.
  Reset;
  raise;
 end;

end;

function TPasLLMLFM3Decoder.DevicePromptLayer(var aLayer:TPasLLMLFM3Layer;var aHidden:TPasLLMFloatDynamicArray;
                                             const aLayerIndex,aPositions,aRoPE:TPasLLMInt32):boolean;
var GPU:TPasLLMBackendGPU;
    Context:TPasLLMGPUContext;
    Matrices:TPasLLMLFM3Matrices;
    Block:TPasLLMLFM3DeviceBlock;
    Input,Raw,Filtered,Queries,Keys,Values,Filter,History,Source,Target:TPasLLMGPUBuffer;
    Params:TPasLLMFloatDynamicArray;
    Width,KVWidth,RawWidth,Position,Rows,Slot,Table,OutputWidth:TPasLLMInt32;
    Limit:TPasLLMUInt64;
    IsConv:boolean;
begin

 result:=false;
 GPU:=fWeights.DeviceForLayer(aLayer.Prefix);
 if not assigned(GPU) then begin
  exit;
 end;
 Context:=GPU.GPUContext;
 Context.Lock.Acquire;
 try
  if (not Matrices.Resolve(self,aLayer)) or (not Block.Prepare(self,GPU,aLayer,true)) then begin
   exit;
  end;
  Block.Positions:=aPositions;
  IsConv:=aLayer.Kind=TPasLLMLFM3LayerKind.Convolution;
  Width:=fHeads*fHeadWidth;
  KVWidth:=fKVHeads*fHeadWidth;
  RawWidth:=3*fWidth;
  OutputWidth:=fWidth;
  if not IsConv then begin
   if (fHeadWidth>512) or ((TPasLLMInt64(fHeads)+fKVHeads)>65535) then begin
    exit;
   end;
   RawWidth:=CheckedCount((TPasLLMInt64(Width)+fHeads)+(2*TPasLLMInt64(KVWidth)));
   OutputWidth:=Width;
  end;

  // Reserve the entire layer before recording its first history update.
  Limit:=min(TPasLLMUInt64(high(TPasLLMSizeInt)),Context.MaximumStorageBufferRange) div sizeof(TPasLLMFloat);
  Limit:=min(Limit,TPasLLMUInt64(high(TPasLLMInt32)));
  if (TPasLLMUInt64(max(max(RawWidth,OutputWidth),Block.Gate.Rows))*aPositions>Limit) or
     (TPasLLMUInt64(length(aHidden))+(3*TPasLLMUInt64(fHeadWidth)*aPositions)>Limit) then begin
   exit;
  end;
  Raw:=fWeights.Scratch(Context,0,RawWidth*aPositions,true);
  Filtered:=fWeights.Scratch(Context,1,OutputWidth*aPositions,true);
  Block.Residual:=fWeights.Scratch(Context,3,length(aHidden),true);
  Block.Branch:=fWeights.Scratch(Context,4,length(aHidden),true);
  Block.GateValues:=fWeights.Scratch(Context,5,Block.Gate.Rows*aPositions,true);
  Block.UpValues:=fWeights.Scratch(Context,6,Block.Up.Rows*aPositions,true);
  if (not assigned(Raw)) or (not assigned(Filtered)) or (not assigned(Block.Residual)) or (not assigned(Block.Branch)) or
     (not assigned(Block.GateValues)) or (not assigned(Block.UpValues)) or (not fWeights.TryPrepareReadback(Context,length(aHidden))) then begin
   exit;
  end;
  if IsConv then begin
   if not assigned(aLayer.History) then begin
    SetLength(aLayer.History,fWidth*fKernel);
   end;
   Filter:=fWeights.StateBuffer(Context,aLayer.Filter,false);
   History:=fWeights.StateBuffer(Context,aLayer.History);
   if (not assigned(Filter)) or (not assigned(History)) then begin
    exit;
   end;
   Params:=aHidden;
  end else begin
   if not PrepareKV(aLayer,KVWidth,(fPosition+aPositions)-1,Rows,Slot) then begin
    exit;
   end;
   Queries:=fWeights.Scratch(Context,2,2*Width,true);
   Keys:=fWeights.StateBuffer(Context,aLayer.Keys);
   Values:=fWeights.StateBuffer(Context,aLayer.Values);
   if (not assigned(Queries)) or (not assigned(Keys)) or (not assigned(Values)) then begin
    exit;
   end;

   // Rotary positions are independent of the physical slots in a sliding ring.
   Table:=length(aHidden);
   SetLength(Params,Table+((3*fHeadWidth)*aPositions));
   Move(aHidden[0],Params[0],Table*sizeof(TPasLLMFloat));
   for Position:=0 to aPositions-1 do begin
    WriteRotaryTable(aLayer,aRoPE+Position,Table+(Position*(3*fHeadWidth)),Params);
   end;
  end;
  Input:=fWeights.UploadVector(Context,1,Params,true);
  if not assigned(Input) then begin
   exit;
  end;

  // Project independent positions together and serialize only the dependent ring and KV operations.
  GPU.BeginKernelBatch;
  try
   Block.BeginOperator(Input,Source,Target);
   Matrices.Input.RecordRows(GPU,Source,Raw,aPositions,0,RawWidth,IsConv);
   if IsConv then begin
    for Position:=0 to aPositions-1 do begin
     GPU.RecordKernel(Context.GetKernel('liquidconv',[],[]),[Raw,Filter,History,Filtered,Filter,Filter],
                      ['width','taps','current','inputOffset','outputOffset'],
                      [fWidth,fKernel,(fPosition+Position) mod fKernel,Position*RawWidth,Position*fWidth],
                      min(65535,1+((fWidth-1) div 256)));
     if Verifying and (Position<(aPositions-1)) then begin
      CaptureVerifyStates(Position,aLayerIndex,StatesAt(aLayerIndex,aLayerIndex,(fPosition+Position)+1),true);
     end;
    end;
   end else begin
    Matrices.Gate.RecordRows(GPU,Source,Raw,aPositions,Width,RawWidth,false);
    Matrices.Key.RecordRows(GPU,Source,Raw,aPositions,Width+fHeads,RawWidth,false);
    Matrices.Value.RecordRows(GPU,Source,Raw,aPositions,(Width+fHeads)+KVWidth,RawWidth);
    for Position:=0 to aPositions-1 do begin
     Slot:=fPosition+Position;
     Rows:=Slot+1;
     if aLayer.Kind=TPasLLMLFM3LayerKind.SlidingAttention then begin
      Slot:=Slot mod fWindow;
      Rows:=min(Rows,fWindow);
     end;
     RecordAttentionRow(self,GPU,Raw,Input,Queries,Keys,Values,Filtered,nil,Rows,Slot,
                        length(aHidden)+(Position*(3*fHeadWidth)),Position*RawWidth,Position*Width,true);
     if Verifying and (aLayer.Kind=TPasLLMLFM3LayerKind.SlidingAttention) and (Position<(aPositions-1)) then begin
      CaptureVerifyStates(Position,aLayerIndex,StatesAt(aLayerIndex,aLayerIndex,(fPosition+Position)+1),true);
     end;
    end;
   end;
   Matrices.Output.RecordRows(GPU,Filtered,Target,aPositions,0,fWidth);
   Block.Finish(Input,fWeights.VectorOutput);
  except
   GPU.EndKernelBatch(false);
   raise;
  end;
  GPU.EndKernelBatch(true);
  Context.ReadBuffer(fWeights.VectorOutput,0,pointer(aHidden),length(aHidden)*sizeof(TPasLLMFloat));
  fWeights.CountResident(Matrices.Tiles+Block.Tiles);
  result:=true;
 finally
  Context.Lock.Release;
 end;

end;

procedure TPasLLMLFM3Decoder.StepBlock(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                       out aRows:TPasLLMFloatDynamicArrayDynamicArray);
var First,Positions,Index,Position,Column,Width,KVWidth,Rows,Slot:TPasLLMInt32;
    Layer:PPasLLMLFM3Layer;
    Hidden,Input,Branch,Projected,Queries,Keys,Values,Gates,Up,Row,Query,Key:TPasLLMFloatDynamicArray;
    Value:PPasLLMFloat;
    Rope:TPasLLMLanguagePosition;

 function Ready:boolean;
 var LayerIndex:TPasLLMInt32;
     Current:PPasLLMLFM3Layer;
     Matrices:TPasLLMLFM3Matrices;
 begin
  for LayerIndex:=0 to length(fLayers)-1 do begin
   Current:=@fLayers[LayerIndex];
   if assigned(fWeights.DeviceForLayer(Current^.Prefix)) and
      ((not Matrices.Resolve(self,Current^)) or (not assigned(fWeights.CachedMatrix(Current^.Prefix+'ffn_gate.weight'))) or
       (not assigned(fWeights.CachedMatrix(Current^.Prefix+'ffn_up.weight'))) or
       (not assigned(fWeights.CachedMatrix(Current^.Prefix+'ffn_down.weight')))) then begin
    result:=false;
    exit;
   end;
  end;
  result:=true;
 end;

 procedure SingleStep;
 var Axis:TPasLLMInt32;
 begin
  for Axis:=0 to length(Rope)-1 do begin
   Rope[Axis]:=aRoPE+First;
  end;
  Step(aTokens[First],aPosition+First,Rope,nil,aRows[First]);
  inc(First);
 end;

 function Project(const aSuffix:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aExpected:TPasLLMInt32):TPasLLMFloatDynamicArray;
 begin
  result:=fWeights.LinearRows(Layer^.Prefix+aSuffix,aInput,aWidth);
  if aExpected>0 then begin
   RequireSize(result,TPasLLMInt64(Positions)*aExpected,aSuffix);
  end;
 end;

begin

 // Validate all input positions before updating either the convolution or the attention history.
 if (aPosition<>fPosition) or (length(aTokens)<1) or (length(aTokens)>32) or
    (length(aTokens)>(fContext-aPosition)) then begin
  raise EArgumentException.Create('Invalid LFM3 prompt block');
 end;
 for Index:=0 to length(aTokens)-1 do begin
  if (aTokens[Index]<0) or (aTokens[Index]>=fVocab) then begin
   raise EArgumentException.Create('Invalid LFM3 prompt token');
  end;
 end;
 SetLength(aRows,length(aTokens));
 First:=0;
 try

  // The first device visit admits packed matrices. Streaming placements keep their bounded token path.
  if (not Verifying) and (not Ready) then begin
   SingleStep;
   if not Ready then begin
    while First<length(aTokens) do begin
     SingleStep;
    end;
   end;
  end;
  Positions:=length(aTokens)-First;
  if (not Verifying) and (Positions<=1) then begin
   if Positions=1 then begin
    SingleStep;
   end;
   exit;
  end;

  // Prompt positions share each matrix while retaining a separate residual and output row.
  Width:=fHeads*fHeadWidth;
  KVWidth:=fKVHeads*fHeadWidth;
  SetLength(Hidden,CheckedCount(TPasLLMInt64(Positions)*fWidth));
  for Position:=0 to Positions-1 do begin
   Row:=fWeights.Slice(fEmbedding,TPasLLMInt64(aTokens[First+Position])*fWidth,fWidth);
   RequireSize(Row,fWidth,'input embedding');
   Move(Row[0],Hidden[Position*fWidth],fWidth*SizeOf(TPasLLMFloat));
  end;

  for Index:=0 to length(fLayers)-1 do begin
   Layer:=@fLayers[Index];
   if length(Layer^.OperatorNorm)=0 then begin
    LoadLayer(Layer^);
   end;
   if DevicePromptLayer(Layer^,Hidden,Index,Positions,aRoPE+First) then begin
    continue;
   end;
   Input:=NormalizedInput(Layer^,Hidden);

   if Layer^.Kind=TPasLLMLFM3LayerKind.Convolution then begin

    // Apply the shared projection to all rows, then advance the ring in order.
    Projected:=Project(Name('conv.in_proj.weight','shortconv.in_proj.weight'),Input,fWidth,3*fWidth);
    fWeights.ReleaseState(Layer^.History,true);
    if not assigned(Layer^.History) then begin
     SetLength(Layer^.History,fWidth*fKernel);
    end;
    SetLength(Branch,length(Hidden));
    for Position:=0 to Positions-1 do begin
     Query:=copy(Projected,(Position*3)*fWidth,3*fWidth);
     Row:=FilterRow(Layer^,Query,(fPosition+Position) mod fKernel);
     if Verifying then begin
      CaptureVerifyStates(Position,Index,StatesAt(Index,Index,(fPosition+Position)+1));
     end;
     Move(Row[0],Branch[Position*fWidth],fWidth*SizeOf(TPasLLMFloat));
    end;
    Branch:=Project(Name('conv.out_proj.weight','shortconv.out_proj.weight'),Branch,fWidth,fWidth);
    if fUseConvBias then begin
     for Position:=0 to Positions-1 do begin
      for Column:=0 to fWidth-1 do begin
       Value:=@Branch[(Position*fWidth)+Column];
       Value^:=Value^+Layer^.OutputBias[Column];
      end;
     end;
    end;

   end else begin

    // A row can see only the cache prefix already written, including across sliding-window wraparound.
    fWeights.LinearQKV(Layer^.Prefix+Name('self_attn.q_proj.weight','attn_q.weight'),
                       Layer^.Prefix+Name('self_attn.k_proj.weight','attn_k.weight'),
                       Layer^.Prefix+Name('self_attn.v_proj.weight','attn_v.weight'),Input,fWidth,Queries,Keys,Values);
    RequireSize(Queries,TPasLLMInt64(Positions)*Width,'attention queries');
    RequireSize(Keys,TPasLLMInt64(Positions)*KVWidth,'attention keys');
    RequireSize(Values,length(Keys),'attention values');
    Gates:=Project(Name('self_attn.gate_proj.weight','attn_gate.weight'),Input,fWidth,fHeads);
    fWeights.ReleaseState(Layer^.Keys,true);
    fWeights.ReleaseState(Layer^.Values,true);
    SetLength(Branch,CheckedCount(TPasLLMInt64(Positions)*Width));
    for Position:=0 to Positions-1 do begin
     PrepareKV(Layer^,KVWidth,fPosition+Position,Rows,Slot,true);
     Query:=copy(Queries,Position*Width,Width);
     Key:=copy(Keys,Position*KVWidth,KVWidth);
     Row:=AttentionRow(Layer^,Query,Key,copy(Values,Position*KVWidth,KVWidth),copy(Gates,Position*fHeads,fHeads),
                       (aRoPE+First)+Position,Rows,Slot);
     if Verifying and (Layer^.Kind=TPasLLMLFM3LayerKind.SlidingAttention) then begin
      CaptureVerifyStates(Position,Index,StatesAt(Index,Index,(fPosition+Position)+1));
     end;
     Move(Row[0],Branch[Position*Width],Width*SizeOf(TPasLLMFloat));
    end;
    Branch:=Project(Name('self_attn.o_proj.weight','attn_output.weight'),Branch,Width,fWidth);

   end;

   // Normalize each residual row independently and evaluate all feedforward projections as matrices.
   if fSandwich then begin
    Normalize(Branch,Layer^.PostOperatorNorm);
   end;
   Add(Hidden,Branch);
   Input:=copy(Hidden);
   Normalize(Input,Layer^.FFNNorm);
   fWeights.LinearPair(Layer^.Prefix+Name('feed_forward.w1.weight','ffn_gate.weight'),
                       Layer^.Prefix+Name('feed_forward.w3.weight','ffn_up.weight'),Input,fWidth,Gates,Up);
   RequireSize(Up,length(Gates),'feed-forward gates');
   fWeights.Activate(pointer(Gates),length(Gates),TPasLLMActivation.SwiGLU,0.0,nil,pointer(Up));
   Branch:=Project(Name('feed_forward.w2.weight','ffn_down.weight'),Gates,length(Gates) div Positions,fWidth);
   if fSandwich then begin
    Normalize(Branch,Layer^.PostFFNNorm);
   end;
   Add(Hidden,Branch);
  end;

  if Verifying then begin
   for Position:=0 to Positions-1 do begin
    CaptureVerifyHidden(Position,copy(Hidden,Position*fWidth,fWidth));
   end;
  end;
  Normalize(Hidden,fFinalNorm);
  for Position:=0 to Positions-1 do begin
   aRows[First+Position]:=copy(Hidden,Position*fWidth,fWidth);
  end;
  inc(fPosition,Positions);
 except
  Reset;
  raise;
 end;

end;

procedure TPasLLMLFM3Decoder.VerifyRows(const aTokens:array of TPasLLMInt32;const aPosition,aRoPE:TPasLLMInt32;
                                       out aRows:TPasLLMFloatDynamicArrayDynamicArray);
begin
 StepBlock(aTokens,aPosition,aRoPE,aRows);
end;

function TPasLLMLFM3Decoder.OutputWeight:string;
begin
 result:=fOutput;
end;

function TPasLLMLFM3Decoder.Logits(const aHidden:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
begin
 result:=fWeights.Linear(fOutput,aHidden);
end;

function TPasLLMLFM3Decoder.EncodeImage(const aImage:TPasLLMLanguageImage):TPasLLMLanguageImageTokens;
begin
 result:=Default(TPasLLMLanguageImageTokens);
 raise EArgumentException.Create('LFM3-1.7B accepts text input');
end;

end.
