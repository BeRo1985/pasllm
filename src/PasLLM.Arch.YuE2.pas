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
unit PasLLM.Arch.YuE2;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasLLM.Types,PasLLM.Tensor,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.YuE2.VAE;

// Transformer dimensions and token IDs shared by the text, score and music streams.
const YuE2Vocab=184704;
      YuE2Width=2048;
      YuE2LayerCount=28;
      YuE2Context=24576;
      YuE2EOD=151643;
      YuE2ABCStart=151847;
      YuE2ABCEnd=151848;
      YuE2MusicStart=151851;
      YuE2MusicEnd=151852;
      YuE2CodecOffset=151853;
      YuE2CodecSize=32768;

// Key and value history for one YuE2 transformer layer.
type TPasLLMYuE2KV=record
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
     end;
     TPasLLMYuE2Cache=array[0..YuE2LayerCount-1] of TPasLLMYuE2KV;

     // Generates semantic tokens and synthesizes the corresponding acoustic latents.
     { TPasLLMYuE2 }
     TPasLLMYuE2=class
      private
       fFile:TPasLLMSafeTensorsCheckpoint;
       fOps:TPasLLMCondLayers;
       fPacked:TStringList;
       function Parameter(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
       function Vector(const aName:string;const aWidth:TPasLLMInt32):TPasLLMCondTensor;
       function Linear(const aName:string;const aInput:TPasLLMCondTensor;const aOutputs:TPasLLMInt32):TPasLLMCondTensor;
       function Affine(const aName:string;const aInput:TPasLLMCondTensor;const aOutputs:TPasLLMInt32):TPasLLMCondTensor;
       function Blocks(const aInput:TPasLLMFloatDynamicArray;const aPosition:TPasLLMInt32;const aAcoustic:boolean;
                       var aCache:TPasLLMYuE2Cache):TPasLLMFloatDynamicArray;
      protected
       function Velocity(const aState,aPositionEmbedding:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat;
                         const aPrefixLength:TPasLLMInt32;var aCache:TPasLLMYuE2Cache):TPasLLMFloatDynamicArray;
      public
       // Takes ownership of the execution layers.
       constructor Create(const aDirectory:string;const aOps:TPasLLMCondLayers);
       destructor Destroy; override;
       function Autoregressive(const aIDs:TPasLLMInt32DynamicArray;var aCache:TPasLLMYuE2Cache;
                               const aNeedLogits:boolean=true):TPasLLMFloatDynamicArray;
       // A minimum keeps the music end out of the draw until that many music tokens are drawn; the score stage takes
       // none.
       function GenerateTokens(const aPrefix,aNegative:TPasLLMInt32DynamicArray;const aABC:boolean;
                               const aLimit:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                               const aProgress:TPasLLMYuE2Progress=nil;const aMinimum:TPasLLMInt32=0):TPasLLMInt32DynamicArray;
       function Synthesize(const aPrefix,aCodes:TPasLLMInt32DynamicArray;const aNoise:TPasLLMFloatDynamicArray;
                           const aSteps:TPasLLMInt32;const aProgress:TPasLLMYuE2Progress=nil):TPasLLMFloatDynamicArray;
     end;

function YuE2Noise(const aFrames:TPasLLMInt32;const aSeed:TPasLLMUInt64):TPasLLMFloatDynamicArray;

implementation

uses Math,PasLLM.Backend.CPU,PasLLM.Backend.GPU,GUSL.ShaderLanguage.Types,PasLLM.Arch.ACEStep.Condition.GPU;

type TPasLLMYuE2DeviceLayer=record
      InputNorm:TPasLLMGPUBuffer;
      PostNorm:TPasLLMGPUBuffer;
      QNorm:TPasLLMGPUBuffer;
      KNorm:TPasLLMGPUBuffer;
      Q:TPasLLMGPUBuffer;
      K:TPasLLMGPUBuffer;
      V:TPasLLMGPUBuffer;
      O:TPasLLMGPUBuffer;
      Gate:TPasLLMGPUBuffer;
      Up:TPasLLMGPUBuffer;
      Down:TPasLLMGPUBuffer;
      Keys:TPasLLMGPUBuffer;
      Values:TPasLLMGPUBuffer;
     end;

     // Holds GPU buffers and incremental attention state for guided decoding.
     { TPasLLMYuE2Decoder }
     TPasLLMYuE2Decoder=class
      private
       fModel:TPasLLMYuE2;
       fBackend:TPasLLMBackendGPU;
       fContext:TPasLLMGPUContext;
       fOwned:TList;
       fHistoryReady:boolean;
       fLayers:array[0..YuE2LayerCount-1] of TPasLLMYuE2DeviceLayer;
       fBranches:TPasLLMInt32;
       fFirst:TPasLLMInt32;
       fCount:TPasLLMInt32;
       fBase:array[0..1] of TPasLLMInt32;
       fPosition:array[0..1] of TPasLLMInt32;
       fHidden:TPasLLMGPUBuffer;
       fNorm:TPasLLMGPUBuffer;
       fQuery:TPasLLMGPUBuffer;
       fKey:TPasLLMGPUBuffer;
       fScratch:TPasLLMGPUBuffer;
       fGate:TPasLLMGPUBuffer;
       fUp:TPasLLMGPUBuffer;
       fRotary:TPasLLMGPUBuffer;
       fLogits:TPasLLMGPUBuffer;
       fTiles:TPasLLMGPUBuffer;
       fFinalNorm:TPasLLMGPUBuffer;
       fHead:TPasLLMGPUBuffer;
       fProjection:TPasLLMGPUKernel;
       fRMS:TPasLLMGPUKernel;
       fRotate:TPasLLMGPUKernel;
       fAttention:TPasLLMGPUKernel;
       fMerge:TPasLLMGPUKernel;
       fAdd:TPasLLMGPUKernel;
       fGated:TPasLLMGPUKernel;
       function Allocate(const aFloats:TPasLLMInt32;const aOptional:boolean=false):TPasLLMGPUBuffer;
       function NormWeight(const aName:string;const aWidth:TPasLLMInt32):TPasLLMGPUBuffer;
       function MatrixWeight(const aName:string):TPasLLMGPUBuffer;
       procedure Project(const aInput,aWeight,aOutput:TPasLLMGPUBuffer;const aDepth,aWidth,aFirst,aOffset0,aOffset1:TPasLLMInt32);
       procedure Normalize(const aInput,aWeight,aOutput:TPasLLMGPUBuffer;const aWidth,aRows:TPasLLMInt32);
       procedure Rotate(const aInput,aOutput:TPasLLMGPUBuffer;const aHeads,aBranch,aTarget:TPasLLMInt32);
       procedure Attend(const aLayer:TPasLLMYuE2DeviceLayer;const aBranch:TPasLLMInt32);
       procedure AddResidual;
       procedure RecordLayer(const aLayer:TPasLLMYuE2DeviceLayer);
      public
       constructor Create(const aModel:TPasLLMYuE2;var aPositive,aNegative:TPasLLMYuE2Cache;
                          const aLimit,aFirst,aLast:TPasLLMInt32);
       destructor Destroy; override;
       procedure Advance(const aID:TPasLLMInt32;var aPositive,aNegative:TPasLLMFloatDynamicArray);
     end;

{ TPasLLMYuE2Decoder }

// Reserve the GPU state for the guided token decoder and its two branch histories.
constructor TPasLLMYuE2Decoder.Create(const aModel:TPasLLMYuE2;var aPositive,aNegative:TPasLLMYuE2Cache;
                                      const aLimit,aFirst,aLast:TPasLLMInt32);
var Layer,Capacity,Longest:TPasLLMInt32;
    Block,Attn,MLP:string;

 procedure UploadPrefix(var aSource:TPasLLMYuE2KV;const aTarget:TPasLLMYuE2DeviceLayer;const aBase:TPasLLMInt32);
 var Offset,Bytes:TPasLLMSizeInt;
 begin
  Offset:=(TPasLLMSizeInt(aBase)*1024)*SizeOf(TPasLLMFloat);
  Bytes:=length(aSource.Keys)*SizeOf(TPasLLMFloat);
  fContext.WriteBuffer(aTarget.Keys,Offset,Pointer(aSource.Keys),Bytes);
  fContext.WriteBuffer(aTarget.Values,Offset,Pointer(aSource.Values),Bytes);
  aSource:=Default(TPasLLMYuE2KV);
 end;

begin

 inherited Create;
 fOwned:=TList.Create;
 fModel:=aModel;
 fBackend:=TPasLLMCondLayersGPU(aModel.fOps).Backend;
 fContext:=fBackend.GPUContext;
 fFirst:=aFirst;
 fCount:=(aLast-aFirst)+1;

 // The two histories grow independently in disjoint regions of each layer's buffers.
 fBranches:=1;
 fPosition[0]:=length(aPositive[0].Keys) div 1024;
 Capacity:=(fPosition[0]+aLimit)-1;
 Longest:=Capacity;

 if length(aNegative[0].Keys)>0 then begin
  fBranches:=2;
  fBase[1]:=Capacity;
  fPosition[1]:=length(aNegative[0].Keys) div 1024;
  inc(Capacity,(fPosition[1]+aLimit)-1);
  Longest:=max(Longest,(fPosition[1]+aLimit)-1);
 end;

 fContext.Lock.Acquire;

 try

  // Reuse the same activation and attention workspace across all layers and steps.
  fHidden:=Allocate(fBranches*YuE2Width);
  fNorm:=Allocate(fBranches*YuE2Width);
  fQuery:=Allocate(fBranches*YuE2Width);
  fKey:=Allocate(fBranches*1024);
  fScratch:=Allocate(fBranches*YuE2Width);
  fGate:=Allocate(fBranches*6144);
  fUp:=Allocate(fBranches*6144);
  fRotary:=Allocate(fBranches*128);
  fLogits:=Allocate(fBranches*fCount);
  fProjection:=fContext.GetKernel('condvector',[],[]);
  fRMS:=fContext.GetKernel('rmsnorm',[],[]);
  fRotate:=fContext.GetKernel('rope',[],[]);
  fGated:=fContext.GetKernel('gated',[],[]);
  fAdd:=fContext.GetKernel('add',[],[]);

  // The tiled attention kernel uses four native 32-lane subgroups per workgroup.
  if [TGUSLCapability.SubgroupShuffle,TGUSLCapability.SubgroupArithmetic]<=fContext.Capabilities then begin
   fTiles:=Allocate((16*((Longest+31) div 32))*130);
   fAttention:=fContext.GetKernel('attention',['groupSize','tiled'],[128,1]);
   fMerge:=fContext.GetKernel('attentionmerge',[],[]);
  end else begin
   fAttention:=fContext.GetKernel('attention',[],[]);
  end;

  // Resolve each layer's weights and the vocabulary projection once.
  for Layer:=0 to length(fLayers)-1 do begin
   Block:='model.layers.'+IntToStr(Layer);
   Attn:=Block+'.self_attn.';
   MLP:=Block+'.mlp.';
   fLayers[Layer].InputNorm:=NormWeight(Block+'.input_layernorm.weight',YuE2Width);
   fLayers[Layer].PostNorm:=NormWeight(Block+'.post_attention_layernorm.weight',YuE2Width);
   fLayers[Layer].QNorm:=NormWeight(Attn+'q_norm.weight',128);
   fLayers[Layer].KNorm:=NormWeight(Attn+'k_norm.weight',128);
   fLayers[Layer].Q:=MatrixWeight(Attn+'q_proj');
   fLayers[Layer].K:=MatrixWeight(Attn+'k_proj');
   fLayers[Layer].V:=MatrixWeight(Attn+'v_proj');
   fLayers[Layer].O:=MatrixWeight(Attn+'o_proj');
   fLayers[Layer].Gate:=MatrixWeight(MLP+'gate_proj');
   fLayers[Layer].Up:=MatrixWeight(MLP+'up_proj');
   fLayers[Layer].Down:=MatrixWeight(MLP+'down_proj');
  end;

  fFinalNorm:=NormWeight('model.norm.weight',YuE2Width);
  fHead:=MatrixWeight('lm_head');

  // Preserve the host histories until the device has accepted the entire reservation.
  for Layer:=0 to length(fLayers)-1 do begin

   fLayers[Layer].Keys:=Allocate(Capacity*1024,true);

   if not assigned(fLayers[Layer].Keys) then begin
    exit;
   end;

   fLayers[Layer].Values:=Allocate(Capacity*1024,true);

   if not assigned(fLayers[Layer].Values) then begin
    exit;
   end;

  end;

  // Transfer each prefix once and release its host storage as the upload completes.
  for Layer:=0 to length(fLayers)-1 do begin
   UploadPrefix(aPositive[Layer],fLayers[Layer],0);

   if fBranches=2 then begin
    UploadPrefix(aNegative[Layer],fLayers[Layer],fBase[1]);
   end;
  end;

  fHistoryReady:=true;

 finally
  fContext.Lock.Release;
 end;

end;

// Release the decoder's owned device buffers in reverse order.
destructor TPasLLMYuE2Decoder.Destroy;
var Index:TPasLLMInt32;
    Buffer:TPasLLMGPUBuffer;
begin

 if assigned(fOwned) then begin
  for Index:=fOwned.Count-1 downto 0 do begin
   Buffer:=TPasLLMGPUBuffer(fOwned[Index]);
   FreeAndNil(Buffer);
  end;

  FreeAndNil(fOwned);
 end;

 inherited Destroy;

end;

// Reserve device buffers for both guidance branches and their cached history.
function TPasLLMYuE2Decoder.Allocate(const aFloats:TPasLLMInt32;const aOptional:boolean):TPasLLMGPUBuffer;
var Bytes:TPasLLMSizeInt;
begin

 Bytes:=TPasLLMSizeInt(aFloats)*SizeOf(TPasLLMFloat);

 if aOptional then begin
  result:=fContext.TryAllocateDeviceBuffer(Bytes);
 end else begin
  result:=fContext.AllocateBuffer(Bytes,TPasLLMGPUBufferUsage.DeviceLocal);
 end;

 // Transfer ownership only after adding the buffer to the cleanup list.
 if assigned(result) then begin
  try
   fOwned.Add(result);
  except
   FreeAndNil(result);
   raise;
  end;
 end;

end;

function TPasLLMYuE2Decoder.NormWeight(const aName:string;const aWidth:TPasLLMInt32):TPasLLMGPUBuffer;
var Values:TPasLLMFloatDynamicArray;
begin
 Values:=fModel.Parameter(aName,[aWidth]).ReadAsFloats;
 result:=Allocate(aWidth);
 fContext.WriteBuffer(result,0,Pointer(Values),aWidth*SizeOf(TPasLLMFloat));
end;

function TPasLLMYuE2Decoder.MatrixWeight(const aName:string):TPasLLMGPUBuffer;
var Index:TPasLLMInt32;
    Tensor:TPasLLMTensor;
begin
 // The prefill has already validated and uploaded all AR projection weights.
 if not fModel.fPacked.Find(aName,Index) then begin
  raise EReadError.Create('Missing YuE2 prefill weight '+aName);
 end;

 Tensor:=TPasLLMTensor(fModel.fPacked.Objects[Index]);
 result:=fContext.GetWeight(Tensor.Values,Tensor.Size*2,fModel);
end;

procedure TPasLLMYuE2Decoder.Project(const aInput,aWeight,aOutput:TPasLLMGPUBuffer;
                                     const aDepth,aWidth,aFirst,aOffset0,aOffset1:TPasLLMInt32);
begin
 fBackend.RecordKernel(fProjection,[aInput,aWeight,aOutput],['depth','first','count','branches','target0','target1'],
                       [aDepth,aFirst,aWidth,fBranches,aOffset0,aOffset1],(aWidth+3) div 4);
end;

procedure TPasLLMYuE2Decoder.Normalize(const aInput,aWeight,aOutput:TPasLLMGPUBuffer;const aWidth,aRows:TPasLLMInt32);
begin
 fBackend.RecordKernel(fRMS,[aInput,aWeight,aOutput],
                       ['count','rows','xCount1','xCount2','xStride1','yCount1','yCount2','yStride1','epsilon'],
                       [aWidth,aRows,aRows,1,aWidth,aRows,1,aWidth,PPasLLMUInt32(@PasLLMCondEpsilon)^],aRows);
end;

procedure TPasLLMYuE2Decoder.Rotate(const aInput,aOutput:TPasLLMGPUBuffer;const aHeads,aBranch,aTarget:TPasLLMInt32);
begin
 fBackend.RecordKernel(fRotate,[aInput,aOutput,fRotary],
                       ['headDim','heads','columns','nonInterleaved','aOffset','aStride1','yOffset','yStride1','tableOffset'],
                       [128,aHeads,1,1,(aBranch*aHeads)*128,128,aTarget,128,aBranch*128],1,aHeads);
end;

// Compute grouped attention over the visible key and value rows.
procedure TPasLLMYuE2Decoder.Attend(const aLayer:TPasLLMYuE2DeviceLayer;const aBranch:TPasLLMInt32);
var Target:TPasLLMGPUBuffer;
    Count,Tiles,Offset:TPasLLMInt32;
begin

 // Each query sees only the initialized rows of its own branch.
 Count:=fPosition[aBranch]+1;
 Offset:=aBranch*YuE2Width;
 Tiles:=1;
 Target:=fScratch;

 if assigned(fTiles) then begin
  Target:=fTiles;
  Tiles:=(Count+31) div 32;
 end;

 fBackend.RecordKernel(fAttention,[fQuery,aLayer.Keys,aLayer.Values,Target],
                       ['headDim','queryHeads','keyValueHeads','columns','position','maximumSequenceLength',
                        'qOffset','kOffset','vOffset','yOffset','qStride','kStride','vStride','yStride'],
                       [128,16,8,1,Count-1,Count,Offset,fBase[aBranch]*1024,fBase[aBranch]*1024,Offset,
                        YuE2Width,1024,1024,YuE2Width],16,1,Tiles);

 if assigned(fTiles) then begin
  fBackend.RecordKernel(fMerge,[fTiles,fScratch],['headDim','heads','count','yOffset','yStride'],
                        [128,16,Tiles,Offset,YuE2Width],16);
 end;

end;

procedure TPasLLMYuE2Decoder.AddResidual;
begin
 fBackend.RecordKernel(fAdd,[fHidden,fNorm,fHidden,fHidden],
                       ['count','rows','aCount1','aCount2','aStride1','bCount1','bCount2','bStride1',
                        'yCount1','yCount2','yStride1','bRows','factor'],
                       [YuE2Width,fBranches,fBranches,1,YuE2Width,fBranches,1,YuE2Width,fBranches,1,YuE2Width,
                        fBranches,$3f800000],YuE2Width div 256,fBranches);
end;

// Record the GPU operations for one decoder layer.
procedure TPasLLMYuE2Decoder.RecordLayer(const aLayer:TPasLLMYuE2DeviceLayer);
var Branch:TPasLLMInt32;
begin

 // Project both branches together and store their new values directly in the cache.
 Normalize(fHidden,aLayer.InputNorm,fNorm,YuE2Width,fBranches);
 Project(fNorm,aLayer.Q,fQuery,YuE2Width,YuE2Width,0,0,YuE2Width);
 Project(fNorm,aLayer.K,fKey,YuE2Width,1024,0,0,1024);
 Project(fNorm,aLayer.V,aLayer.Values,YuE2Width,1024,0,fPosition[0]*1024,(fBase[1]+fPosition[1])*1024);

 // Rotate the normalized keys directly into their cache rows before reading the history.
 Normalize(fQuery,aLayer.QNorm,fScratch,128,fBranches*16);

 for Branch:=0 to fBranches-1 do begin
  Rotate(fScratch,fQuery,16,Branch,Branch*YuE2Width);
 end;

 // The key cache shares layout with the attention inputs.
 Normalize(fKey,aLayer.KNorm,fNorm,128,fBranches*8);

 for Branch:=0 to fBranches-1 do begin
  Rotate(fNorm,aLayer.Keys,8,Branch,(fBase[Branch]+fPosition[Branch])*1024);
  Attend(aLayer,Branch);
 end;

 // Complete the attention and SwiGLU residuals into the next layer's input.
 Project(fScratch,aLayer.O,fNorm,YuE2Width,YuE2Width,0,0,YuE2Width);
 AddResidual;
 Normalize(fHidden,aLayer.PostNorm,fNorm,YuE2Width,fBranches);
 Project(fNorm,aLayer.Gate,fGate,YuE2Width,6144,0,0,6144);
 Project(fNorm,aLayer.Up,fUp,YuE2Width,6144,0,0,6144);
 fBackend.RecordKernel(fGated,[fGate,fUp,fGate],
                       ['count','rows','aCount1','aCount2','aStride1','bCount1','bCount2','bStride1','yCount1','yCount2','yStride1'],
                       [6144,fBranches,fBranches,1,6144,fBranches,1,6144,fBranches,1,6144],24,fBranches);
 Project(fGate,aLayer.Down,fNorm,6144,YuE2Width,0,0,YuE2Width);
 AddResidual;

end;

// Append the new token to the device-side decoder state.
procedure TPasLLMYuE2Decoder.Advance(const aID:TPasLLMInt32;var aPositive,aNegative:TPasLLMFloatDynamicArray);
var Input:TPasLLMFloatDynamicArray;
    Table:array[0..255] of TPasLLMFloat;
    Layer,Branch:TPasLLMInt32;
begin

 Input:=fModel.Parameter('model.embed_tokens.weight',[YuE2Vocab,YuE2Width]).ReadAsFloats(TPasLLMInt64(aID)*YuE2Width,YuE2Width);
 fContext.Lock.Acquire;

 try

  // Guidance uses the same selected ID at two distinct absolute rotary positions.
  for Branch:=0 to fBranches-1 do begin
   fContext.WriteBuffer(fHidden,(Branch*YuE2Width)*SizeOf(TPasLLMFloat),Pointer(Input),YuE2Width*SizeOf(TPasLLMFloat));
   CachedRoPEPrepare(@Table[Branch*128],128,fPosition[Branch],1000000.0,128);
  end;

  fContext.WriteBuffer(fRotary,0,@Table[0],(fBranches*128)*SizeOf(TPasLLMFloat));

  // Submit the complete decoder once and project only the vocabulary used by this stage.
  fBackend.BeginKernelBatch;

  try

   for Layer:=0 to length(fLayers)-1 do begin
    RecordLayer(fLayers[Layer]);
   end;

   Normalize(fHidden,fFinalNorm,fNorm,YuE2Width,fBranches);
   Project(fNorm,fHead,fLogits,YuE2Width,fCount,fFirst,0,fCount);

  except
   fBackend.EndKernelBatch(false);
   raise;
  end;

  fBackend.EndKernelBatch(true);

  // The sampler retains its original vocabulary indexing and random draw order.
  fContext.ReadBuffer(fLogits,0,@aPositive[fFirst],fCount*SizeOf(TPasLLMFloat));

  if fBranches=2 then begin
   fContext.ReadBuffer(fLogits,fCount*SizeOf(TPasLLMFloat),@aNegative[fFirst],fCount*SizeOf(TPasLLMFloat));
  end;

  for Branch:=0 to fBranches-1 do begin
   inc(fPosition[Branch]);
  end;

 finally
  fContext.Lock.Release;
 end;

end;

// Number of words in the MT19937 state vector.
const YuE2RandomWordCount=624;

// MT19937 state and position of the next tempered word.
type TPasLLMYuE2Random=record
      Words:array[0..YuE2RandomWordCount-1] of TPasLLMUInt32;
      Position:TPasLLMInt32;
      procedure Seed(const aSeed:TPasLLMUInt64);
      function Next:TPasLLMUInt32;
     end;

// Initialize the MT19937 state words from the supplied seed.
procedure TPasLLMYuE2Random.Seed(const aSeed:TPasLLMUInt64);
var Index:TPasLLMInt32;
    Bits:TPasLLMUInt32;
begin
 Words[0]:=TPasLLMUInt32(aSeed);
 for Index:=1 to YuE2RandomWordCount-1 do begin
  Bits:=Words[Index-1];
  Words[Index]:=TPasLLMUInt32((TPasLLMUInt64(1812433253)*(Bits xor (Bits shr 30)))+TPasLLMUInt32(Index));
 end;
 Position:=YuE2RandomWordCount;
end;

// Twist the MT19937 state when exhausted and temper its next word.
function TPasLLMYuE2Random.Next:TPasLLMUInt32;
var Index:TPasLLMInt32;
begin

 if Position=YuE2RandomWordCount then begin

  for Index:=0 to YuE2RandomWordCount-1 do begin

   result:=(Words[Index] and $80000000) or (Words[(Index+1) mod YuE2RandomWordCount] and $7fffffff);
   Words[Index]:=Words[(Index+397) mod YuE2RandomWordCount] xor (result shr 1);

   if odd(result) then begin
    Words[Index]:=Words[Index] xor $9908b0df;
   end;

  end;

  Position:=0;

 end;

 // Temper the next MT19937 word.
 result:=Words[Position];
 inc(Position);
 result:=result xor (result shr 11);
 result:=result xor ((result shl 7) and $9d2c5680);
 result:=result xor ((result shl 15) and $efc60000);
 result:=result xor (result shr 18);

end;

// Generate the normal noise used to initialize acoustic latents.
function YuE2Noise(const aFrames:TPasLLMInt32;const aSeed:TPasLLMUInt64):TPasLLMFloatDynamicArray;
// A full turn in radians.
const TwoPi:TPasLLMFloat=6.283185307179586;
var Generator:TPasLLMYuE2Random;
    Index,Lane:TPasLLMInt32;
    Radius,Angle:TPasLLMFloat;
begin

 result:=nil;

 if (aFrames<1) or (aFrames>(high(TPasLLMInt32) div 64)) then begin
  raise EArgumentException.Create('Invalid YuE2 noise frame count');
 end;

 Generator.Seed(aSeed);
 SetLength(result,aFrames*64);

 for Index:=0 to length(result)-1 do begin
  result[Index]:=(Generator.Next and $ffffff)*(1.0/16777216.0);
 end;

 // The CPU reference draws one whole song, then applies Box-Muller to two groups of eight.
 Index:=0;

 while Index<length(result) do begin
  for Lane:=0 to 7 do begin
   Radius:=sqrt((-2.0)*ln(1.0-result[Index+Lane]));
   Angle:=TwoPi*result[(Index+Lane)+8];
   result[Index+Lane]:=Radius*cos(Angle);
   result[(Index+Lane)+8]:=Radius*sin(Angle);
  end;

  inc(Index,16);
 end;

end;

{ TPasLLMYuE2 }

// Open the transformer checkpoint and attach the execution layers.
constructor TPasLLMYuE2.Create(const aDirectory:string;const aOps:TPasLLMCondLayers);
begin

 inherited Create;
 fOps:=aOps;

 if not assigned(fOps) then begin
  raise EArgumentException.Create('Missing YuE2 execution layers');
 end;

 fFile:=TPasLLMSafeTensorsCheckpoint.Create(aDirectory);
 {$if SizeOf(Pointer)>=8}
 // The combined transformer weights exceed a 32-bit process's address space.
 fPacked:=TStringList.Create;
 fPacked.Sorted:=true;
 fPacked.OwnsObjects:=true;
 {$ifend}

end;

destructor TPasLLMYuE2.Destroy;
begin
 if assigned(fOps) then begin
  fOps.ReleasePacked(self);
 end;
 FreeAndNil(fPacked);
 FreeAndNil(fFile);
 FreeAndNil(fOps);
 inherited Destroy;
end;

// Find the checkpoint parameter and verify its expected dimensions.
function TPasLLMYuE2.Parameter(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
var Index:TPasLLMInt32;
begin

 result:=fFile.Find(aName);

 if ((not assigned(result)) or (length(result.Shape)<>length(aShape))) or (result.DataType<>TPasLLMSafeTensorsDataType.BF16) then begin
  raise EReadError.Create('Invalid YuE2 parameter '+aName);
 end;

 for Index:=0 to length(aShape)-1 do begin
  if result.Shape[Index]<>aShape[Index] then begin
   raise EReadError.Create('Unexpected YuE2 parameter shape '+aName);
  end;
 end;

end;

function TPasLLMYuE2.Vector(const aName:string;const aWidth:TPasLLMInt32):TPasLLMCondTensor;
begin
 result:=fOps.Load(Parameter(aName,[aWidth]).ReadAsFloats,aWidth);
end;

// Project the input rows through the named weight matrix.
function TPasLLMYuE2.Linear(const aName:string;const aInput:TPasLLMCondTensor;const aOutputs:TPasLLMInt32):TPasLLMCondTensor;
var Index:TPasLLMInt32;
    Tensor:TPasLLMTensor;
    Source:TPasLLMSafeTensorsTensor;
    Owner:TObject;
    Cached:boolean;
begin

 // Retain the original packed BF16 weights across all solver and token steps.
 Tensor:=nil;
 Cached:=assigned(fPacked) and fPacked.Find(aName,Index);

 try

  if Cached then begin
   Tensor:=TPasLLMTensor(fPacked.Objects[Index]);
  end else begin

   Source:=Parameter(aName+'.weight',[aOutputs,aInput.Width]);
   Tensor:=TPasLLMTensor.Create(CondCount(aOutputs,aInput.Width),TPasLLMTensorDataType.BF16);
   Source.ReadData(Tensor.Values);

   if assigned(fPacked) then begin
    fPacked.AddObject(aName,Tensor);
    Cached:=true;
   end;

  end;

  // Temporary weights have no persistent device cache entry.
  Owner:=nil;

  if Cached then begin
   Owner:=self;
  end;

  result:=fOps.ProjectPacked(aInput,Tensor,Owner);

 finally
  if not Cached then begin
   FreeAndNil(Tensor);
  end;
 end;

end;

function TPasLLMYuE2.Affine(const aName:string;const aInput:TPasLLMCondTensor;const aOutputs:TPasLLMInt32):TPasLLMCondTensor;
begin
 result:=fOps.Combine(Linear(aName,aInput,aOutputs),Vector(aName+'.bias',aOutputs),false);
end;

// Apply the decoder blocks using each layer's cached keys and values.
function TPasLLMYuE2.Blocks(const aInput:TPasLLMFloatDynamicArray;const aPosition:TPasLLMInt32;const aAcoustic:boolean;
                            var aCache:TPasLLMYuE2Cache):TPasLLMFloatDynamicArray;
var Layer,Row,Rows:TPasLLMInt32;
    Block,Attention,MLP,InputNorm,MLPNorm:string;
    Table,Keys,Values:TPasLLMFloatDynamicArray;
    Input,Norm,Rotary,Q,K,V,Skip,Gate,Up:TPasLLMCondTensor;
begin

 // Both branches share absolute rotary positions but have separate projections and norms.
 Rows:=length(aInput) div YuE2Width;

 if (((Rows<1) or (length(aInput)<>(Rows*YuE2Width))) or (aPosition<0)) or ((aPosition+Rows)>YuE2Context) then begin
  raise EArgumentException.Create('YuE2 sequence exceeds the model context');
 end;

 SetLength(Table,Rows*128);

 for Row:=0 to Rows-1 do begin
  CachedRoPEPrepare(@Table[Row*128],128,aPosition+Row,1000000.0,128);
 end;

 if aAcoustic then begin
  Attention:='.nar_self_attn.';
  MLP:='.nar_mlp.';
  InputNorm:='.nar_input_layernorm.weight';
  MLPNorm:='.nar_pre_mlp_layernorm.weight';
 end else begin
  Attention:='.self_attn.';
  MLP:='.mlp.';
  InputNorm:='.input_layernorm.weight';
  MLPNorm:='.post_attention_layernorm.weight';
 end;

 // Keep the AR prefix cache across solver steps. Only AR inference appends to it.
 result:=aInput;

 for Layer:=0 to length(aCache)-1 do begin

  Block:='model.layers.'+IntToStr(Layer);
  fOps.BeginLayer;

  try

   Input:=fOps.Load(result,YuE2Width);
   Rotary:=fOps.Load(Table,128);
   Norm:=fOps.Norm(Input,Vector(Block+InputNorm,YuE2Width));
   Q:=Linear((Block+Attention)+'q_proj',Norm,YuE2Width);
   K:=Linear((Block+Attention)+'k_proj',Norm,1024);
   V:=Linear((Block+Attention)+'v_proj',Norm,1024);
   Q:=fOps.Rotate(fOps.Norm(Q,Vector((Block+Attention)+'q_norm.weight',128)),Rotary);
   K:=fOps.Rotate(fOps.Norm(K,Vector((Block+Attention)+'k_norm.weight',128)),Rotary);
   Keys:=Concat(aCache[Layer].Keys,fOps.Read(K));
   Values:=Concat(aCache[Layer].Values,fOps.Read(V));

   if length(aCache[Layer].Keys)>0 then begin
    K:=fOps.Load(Keys,1024);
    V:=fOps.Load(Values,1024);
   end;

   if not aAcoustic then begin
    aCache[Layer].Keys:=Keys;
    aCache[Layer].Values:=Values;
   end;

   Norm:=fOps.Attend(Q,K,V,nil,(not aAcoustic) and (Rows>1),0);
   Skip:=fOps.Combine(Input,Linear((Block+Attention)+'o_proj',Norm,YuE2Width),false);

   // Apply the branch-specific SwiGLU residual.
   Norm:=fOps.Norm(Skip,Vector(Block+MLPNorm,YuE2Width));
   Gate:=Linear((Block+MLP)+'gate_proj',Norm,6144);
   Up:=Linear((Block+MLP)+'up_proj',Norm,6144);
   result:=fOps.Read(fOps.Combine(Skip,Linear((Block+MLP)+'down_proj',fOps.Combine(Gate,Up,true),YuE2Width),false));

  finally
   fOps.EndLayer;
  end;

 end;

end;

// Run the transformer on the new tokens and compute next-token logits.
function TPasLLMYuE2.Autoregressive(const aIDs:TPasLLMInt32DynamicArray;var aCache:TPasLLMYuE2Cache;
                                    const aNeedLogits:boolean):TPasLLMFloatDynamicArray;
var Embedding:TPasLLMSafeTensorsTensor;
    Rows,Row,Position:TPasLLMInt32;
    Input,Values:TPasLLMFloatDynamicArray;
    Last:TPasLLMCondTensor;
begin

 // Gather only the requested embedding rows from the untied input table.
 Position:=length(aCache[0].Keys) div 1024;
 Rows:=length(aIDs);

 if ((Rows=0) or (Rows>(YuE2Context-Position))) or ((Position>0) and (Rows<>1)) then begin
  raise EArgumentException.Create('Expected a YuE2 prefill or one cached token');
 end;

 Embedding:=Parameter('model.embed_tokens.weight',[YuE2Vocab,YuE2Width]);
 SetLength(Input,Rows*YuE2Width);

 for Row:=0 to Rows-1 do begin

  if (aIDs[Row]<0) or (aIDs[Row]>=YuE2Vocab) then begin
   raise EArgumentException.Create('YuE2 embedding ID outside the vocabulary');
  end;

  Values:=Embedding.ReadAsFloats(TPasLLMInt64(aIDs[Row])*YuE2Width,YuE2Width);
  Move(Values[0],Input[Row*YuE2Width],YuE2Width*SizeOf(TPasLLMFloat));

 end;

 Values:=Blocks(Input,Position,false,aCache);
 result:=nil;

 if aNeedLogits then begin

  // Project only the final position through the checkpoint's distinct language-model head.
  fOps.BeginLayer;

  try
   Last:=fOps.Load(copy(Values,(Rows-1)*YuE2Width,YuE2Width),YuE2Width);
   Last:=fOps.Norm(Last,Vector('model.norm.weight',YuE2Width));
   result:=fOps.Read(Linear('lm_head',Last,YuE2Vocab));
  finally
   fOps.EndLayer;
  end;

 end;

end;

// Token range, sampling limits and penalties for one generation phase.
type TPasLLMYuE2Sampling=record
      First:TPasLLMInt32;
      Last:TPasLLMInt32;
      Stop:TPasLLMInt32;
      Minimum:TPasLLMInt32;
      Window:TPasLLMInt32;
      TopK:TPasLLMInt32;
      Keep:TPasLLMInt32;
      Temperature:TPasLLMFloat;
      TopP:TPasLLMFloat;
      Penalty:TPasLLMFloat;
     end;

// Sample a permitted token after applying repetition, top-k and nucleus filtering.
function SampleToken(const aLogits:TPasLLMFloatDynamicArray;const aHistory:TPasLLMInt32DynamicArray;
                     const aCount:TPasLLMInt32;const aOptions:TPasLLMYuE2Sampling;var aRandom:TPasLLMYuE2Random):TPasLLMInt32;
var Scores,Probability:TPasLLMFloatDynamicArray;
    Sorted,Frequency:TPasLLMInt32DynamicArray;
    Index,ID,Position,Count:TPasLLMInt32;
    Total,Cumulative,Uniform,Best,Ratio:TPasLLMDouble;
    Factor:TPasLLMFloat;
    WordPair:TPasLLMUInt64;
begin

 // Each occurrence in the recent token window contributes one repetition penalty.
 Scores:=copy(aLogits);
 SetLength(Frequency,YuE2Vocab);

 for Index:=max(0,aCount-aOptions.Window) to aCount-1 do begin
  inc(Frequency[aHistory[Index]]);
 end;

 for Index:=max(0,aCount-aOptions.Window) to aCount-1 do begin

  ID:=aHistory[Index];

  if Frequency[ID]>0 then begin

   Factor:=Power(aOptions.Penalty,Frequency[ID]);

   if Scores[ID]<0 then begin
    Scores[ID]:=Scores[ID]*Factor;
   end else begin
    Scores[ID]:=Scores[ID]/Factor;
   end;

   Frequency[ID]:=0;

  end;

 end;

 // Keep the largest legal logits, including ties at the top-k threshold.
 SetLength(Sorted,(aOptions.Last-aOptions.First)+2);
 Count:=0;

 for Index:=aOptions.First to aOptions.Last+1 do begin

  ID:=Index;

  if Index>aOptions.Last then begin
   if aCount<aOptions.Minimum then begin
    break;
   end;

   ID:=aOptions.Stop;
  end;

  if IsNan(Scores[ID]) or IsInfinite(Scores[ID]) then begin
   raise EInvalidOp.Create('Nonfinite YuE2 sampling logit');
  end;

  if (Count>=aOptions.TopK) and (Scores[ID]<Scores[Sorted[aOptions.TopK-1]]) then begin
   continue;
  end;

  Position:=Count;

  while (Position>0) and (Scores[Sorted[Position-1]]<Scores[ID]) do begin
   Sorted[Position]:=Sorted[Position-1];
   dec(Position);
  end;

  Sorted[Position]:=ID;
  inc(Count);

  if (Count>aOptions.TopK) and (Scores[Sorted[aOptions.TopK]]<Scores[Sorted[aOptions.TopK-1]]) then begin
   Count:=aOptions.TopK;
  end;

 end;

 // Normalize the top-k distribution and retain the nucleus through the crossing token.
 SetLength(Probability,YuE2Vocab);
 Total:=0;

 for Index:=0 to Count-1 do begin
  ID:=Sorted[Index];
  Probability[ID]:=exp((Scores[ID]-Scores[Sorted[0]])/aOptions.Temperature);
  Total:=Total+Probability[ID];
 end;

 Cumulative:=0;

 for Index:=0 to Count-1 do begin

  ID:=Sorted[Index];

  if (Index>=aOptions.Keep) and (Cumulative>(aOptions.TopP*Total)) then begin
   Probability[ID]:=0;
  end else begin
   Cumulative:=Cumulative+Probability[ID];
  end;

 end;

 // CPU multinomial draws a double-precision uniform for every vocabulary slot.
 // The maximum probability divided by an exponential draw wins the sample.
 Best:=-1;
 result:=-1;

 for ID:=0 to YuE2Vocab-1 do begin

  WordPair:=TPasLLMUInt64(aRandom.Next) shl 32;
  WordPair:=WordPair or aRandom.Next;

  if Probability[ID]>0 then begin

   Uniform:=(WordPair and $1fffffffffffff)*(1.0/9007199254740992.0);
   Ratio:=Probability[ID]/max(-lnXP1(-Uniform),1e-300);

   if Ratio>Best then begin
    Best:=Ratio;
    result:=ID;
   end;

  end;

 end;

end;

// Generate score and music tokens until an end token or the configured limit; the music stage draws its end token
// neither before its own minimum nor before the requested one.
function TPasLLMYuE2.GenerateTokens(const aPrefix,aNegative:TPasLLMInt32DynamicArray;const aABC:boolean;
                                    const aLimit:TPasLLMInt32;const aSeed:TPasLLMUInt64;
                                    const aProgress:TPasLLMYuE2Progress;const aMinimum:TPasLLMInt32):TPasLLMInt32DynamicArray;
var PositiveCache,NegativeCache:TPasLLMYuE2Cache;
    Positive,Negative:TPasLLMFloatDynamicArray;
    Generator:TPasLLMYuE2Random;
    Options:TPasLLMYuE2Sampling;
    Decoder:TPasLLMYuE2Decoder;
    Step,Index,ID:TPasLLMInt32;
begin

 // Both branches must fit their entire requested budget before the first prefill.
 if ((((aLimit<1) or (aLimit>=YuE2Context)) or (length(aPrefix)=0)) or
    (max(length(aPrefix),length(aNegative))>(YuE2Context-aLimit))) or (aABC and (length(aNegative)>0)) then begin
  raise EArgumentException.Create('Invalid YuE2 token budget or prompt length');
 end;

 // Only the music stage holds back its end token for a requested length.
 if (aMinimum<0) or (aABC and (aMinimum>0)) then begin
  raise EArgumentException.Create('Expected a nonnegative minimum of YuE2 music tokens');
 end;

 Options.Keep:=1;

 if aABC then begin
  Options.First:=0;
  Options.Last:=YuE2EOD-1;
  Options.Stop:=YuE2ABCEnd;
  Options.Minimum:=32;
  Options.TopK:=30;
  Options.Window:=100;
  Options.Penalty:=1.005;
  Options.TopP:=0.9;
  Options.Temperature:=0.7;
 end else begin
  Options.First:=YuE2CodecOffset;
  Options.Last:=(YuE2CodecOffset+YuE2CodecSize)-1;
  Options.Stop:=YuE2MusicEnd;
  Options.Minimum:=200;
  Options.TopK:=100;
  Options.Window:=50;
  Options.Penalty:=1.2;
  Options.TopP:=0.95;
  Options.Temperature:=1.0;
 end;

 // A longer requested minimum keeps the end token out of the candidates for as many draws. The sampler masks it after
 // guidance on the host for every backend and still draws its random words for every vocabulary slot, so a minimum
 // the stage already has changes no draw.
 if Options.Minimum<aMinimum then begin
  Options.Minimum:=aMinimum;
 end;

 // Each stage starts an independent random stream. Only direct generation uses guidance.
 Generator.Seed(aSeed);
 Positive:=Autoregressive(aPrefix,PositiveCache);
 Negative:=nil;

 if length(aNegative)>0 then begin
  Negative:=Autoregressive(aNegative,NegativeCache);
  Options.Keep:=3;
 end;

 // Retain both histories on the GPU across all continuations.
 Decoder:=nil;

 try

  if ((aLimit>1) and assigned(fPacked)) and (fOps is TPasLLMCondLayersGPU) then begin

   Decoder:=TPasLLMYuE2Decoder.Create(self,PositiveCache,NegativeCache,aLimit,
                                      min(Options.First,Options.Stop),max(Options.Last,Options.Stop));

   if not Decoder.fHistoryReady then begin
    FreeAndNil(Decoder);
   end;

  end;

  result:=nil;
  SetLength(result,aLimit);

  for Step:=0 to aLimit-1 do begin

   if length(Negative)>0 then begin
    for Index:=min(Options.First,Options.Stop) to max(Options.Last,Options.Stop) do begin
     Positive[Index]:=Negative[Index]+(1.01*(Positive[Index]-Negative[Index]));
    end;
   end;

   // Report the sample before advancing either branch.
   ID:=SampleToken(Positive,result,Step,Options,Generator);

   if assigned(aProgress) then begin
    aProgress(Step+1,aLimit);
   end;

   if ID=Options.Stop then begin
    SetLength(result,Step);
    break;
   end;

   result[Step]:=ID;

   // Advance both caches with the same chosen token.
   if (Step+1)<aLimit then begin
    if assigned(Decoder) then begin
     Decoder.Advance(ID,Positive,Negative);
    end else begin
     Positive:=Autoregressive([ID],PositiveCache);

     if length(aNegative)>0 then begin
      Negative:=Autoregressive([ID],NegativeCache);
     end;
    end;
   end;

  end;

 finally
  FreeAndNil(Decoder);
 end;

end;

// Evaluate the denoising velocity for the supplied latent state and timestep.
function TPasLLMYuE2.Velocity(const aState,aPositionEmbedding:TPasLLMFloatDynamicArray;const aTime:TPasLLMFloat;
                              const aPrefixLength:TPasLLMInt32;var aCache:TPasLLMYuE2Cache):TPasLLMFloatDynamicArray;
var Features,Padded,Hidden,Time:TPasLLMFloatDynamicArray;
    Index:TPasLLMInt32;
    Angle:TPasLLMDouble;
    Projected,Condition:TPasLLMCondTensor;
begin

 // Embed the current flow time and the two zero boundary frames.
 SetLength(Features,256);

 for Index:=0 to 127 do begin
  Angle:=aTime*exp(((-ln(10000.0))*Index)/128.0);
  Features[Index]:=cos(Angle);
  Features[Index+128]:=sin(Angle);
 end;

 SetLength(Padded,length(aState)+128);
 Move(aState[0],Padded[64],length(aState)*SizeOf(TPasLLMFloat));
 fOps.BeginLayer;

 try

  Time:=fOps.Read(Affine('time_embedder.mlp.0',fOps.Load(Features,256),YuE2Width));

  for Index:=0 to length(Time)-1 do begin
   Time[Index]:=Time[Index]/(1.0+exp(-TPasLLMDouble(Time[Index])));
  end;

  Condition:=Affine('time_embedder.mlp.2',fOps.Load(Time,YuE2Width),YuE2Width);
  Projected:=Affine('vae2llm',fOps.Load(Padded,64),YuE2Width);
  Hidden:=fOps.Read(fOps.Combine(fOps.Combine(Projected,Condition,false),fOps.Load(aPositionEmbedding,YuE2Width),false));

 finally
  fOps.EndLayer;
 end;

 // Every acoustic query sees the AR prefix and all acoustic positions.
 Hidden:=Blocks(Hidden,aPrefixLength,true,aCache);
 fOps.BeginLayer;

 try
  Projected:=fOps.Norm(fOps.Load(Hidden,YuE2Width),Vector('model.norm.weight',YuE2Width));
  result:=copy(fOps.Read(Affine('llm2vae',Projected,64)),64,length(aState));
 finally
  fOps.EndLayer;
 end;

end;

// Integrate the acoustic model from noise to the predicted latent sequence.
function TPasLLMYuE2.Synthesize(const aPrefix,aCodes:TPasLLMInt32DynamicArray;const aNoise:TPasLLMFloatDynamicArray;
                                const aSteps:TPasLLMInt32;const aProgress:TPasLLMYuE2Progress):TPasLLMFloatDynamicArray;
var Cache:TPasLLMYuE2Cache;
    Tokens:TPasLLMInt32DynamicArray;
    State,Mid,VelocityValues,PositionEmbedding:TPasLLMFloatDynamicArray;
    Start,Count,Limit,Step,Index,Completed,Total:TPasLLMInt32;
    DT,Time:TPasLLMFloat;
begin

 // The context contains the text prefix, one codec ID per frame and two acoustic boundaries.
 Limit:=((YuE2Context-length(aPrefix))-3) div 2;

 if ((((Limit<1) or (length(aPrefix)=0)) or (length(aCodes)=0)) or (length(aNoise)<>(TPasLLMInt64(length(aCodes))*64))) or (aSteps<1) then begin
  raise EArgumentException.Create('Invalid YuE2 synthesis context, codes, noise or step count');
 end;

 result:=nil;
 SetLength(result,length(aNoise));
 DT:=1.0/aSteps;
 Total:=(((length(aCodes)-1) div Limit)+1)*aSteps;
 Completed:=0;
 Start:=0;

 while Start<length(aCodes) do begin

  Count:=min(Limit,length(aCodes)-Start);
  Tokens:=copy(aPrefix);
  SetLength(Tokens,(length(aPrefix)+Count)+1);

  for Index:=0 to Count-1 do begin
   if (aCodes[Start+Index]<0) or (aCodes[Start+Index]>=YuE2CodecSize) then begin
    raise EArgumentException.Create('Invalid YuE2 semantic code');
   end;

   Tokens[length(aPrefix)+Index]:=YuE2CodecOffset+aCodes[Start+Index];
  end;

  Tokens[length(Tokens)-1]:=YuE2MusicEnd;
  Cache:=Default(TPasLLMYuE2Cache);
  Autoregressive(Tokens,Cache,false);
  State:=copy(aNoise,Start*64,Count*64);
  PositionEmbedding:=Parameter('latent_pos_embed.pe',[YuE2Context,YuE2Width]).ReadAsFloats(0,(Count+2)*YuE2Width);
  SetLength(Mid,length(State));

  // Integrate the learned velocity from noise at time one to audio at time zero.
  for Step:=0 to aSteps-1 do begin

   Time:=1.0-(Step*DT);
   VelocityValues:=Velocity(State,PositionEmbedding,Time,length(Tokens),Cache);

   for Index:=0 to length(State)-1 do begin
    Mid[Index]:=State[Index]-(VelocityValues[Index]*(DT*0.5));
   end;

   VelocityValues:=Velocity(Mid,PositionEmbedding,Time-(DT*0.5),length(Tokens),Cache);

   for Index:=0 to length(State)-1 do begin
    State[Index]:=State[Index]-(VelocityValues[Index]*DT);
   end;

   inc(Completed);

   if assigned(aProgress) then begin
    aProgress(Completed,Total);
   end;

  end;

  Move(State[0],result[Start*64],length(State)*SizeOf(TPasLLMFloat));
  inc(Start,Count);

 end;

end;

end.
