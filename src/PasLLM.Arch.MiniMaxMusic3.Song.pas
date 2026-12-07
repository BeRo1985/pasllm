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
unit PasLLM.Arch.MiniMaxMusic3.Song;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.Vulkan;

type TPasLLMMiniMaxCodes=array[0..7] of TPasLLMInt32;
     TPasLLMMiniMaxSongTrace=procedure(const aFrame:TPasLLMInt32;const aCodes:TPasLLMMiniMaxCodes) of object;

// The global head begins at the audio-end token. A depth head starts at code zero.
function PasLLMMiniMaxSample(const aLogits:TPasLLMFloatDynamicArray;const aGlobal:boolean;
                             var aState:TPasLLMUInt64):TPasLLMInt32;

// Each emitted frame contains the conditional global state followed by the seven depth states.
function PasLLMMiniMaxSong(const aRoot:string;const aIDs:TPasLLMInt32DynamicArray;const aFrames:TPasLLMInt32;
                           const aSeed:TPasLLMUInt64;const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                           const aLoad,aPrompt,aProgress:TPasLLMCountProgress;
                           const aTrace:TPasLLMMiniMaxSongTrace=nil):TPasLLMFloatDynamicArray;

implementation

uses SysUtils,Classes,Math,Generics.Collections,PasLLM.Tensor,PasLLM.SafeTensors,PasLLM.Backend.CPU,
     PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Condition.GPU,
     PasLLM.Arch.HeartMuLa.Transformer;

// Checkpoint dimensions and the reserved audio token range in the Qwen vocabulary.
const Width=4096;
      FrameWidth=8*Width;
      GlobalLayers=36;
      DepthLayers=4;
      SemanticCount=16384;
      DepthCount=1024;
      TokenOffset=151675;
      EndToken=151670;
      GuidanceToken=151654;
      Vocabulary=200000;
      TopK=50;
      PromptChunk=32;

type { TPasLLMMiniMaxMatrix }
     TPasLLMMiniMaxMatrix=class
      private
       fSource:TPasLLMSafeTensorsTensor;
       fFirst:TPasLLMInt32;
       fCount:TPasLLMInt32;
       fPacked:TPasLLMTensor;
       function ReadPacked:TPasLLMTensor;
      public
       constructor Create(const aSource:TPasLLMSafeTensorsTensor;const aFirst,aCount:TPasLLMInt32);
       destructor Destroy; override;
       function Apply(const aOps:TPasLLMCondLayers;const aInput:TPasLLMCondTensor;const aOwner:TObject):TPasLLMCondTensor;
     end;

     TPasLLMMiniMaxLayer=record
      InputNorm:TPasLLMFloatDynamicArray;
      PostNorm:TPasLLMFloatDynamicArray;
      QNorm:TPasLLMFloatDynamicArray;
      KNorm:TPasLLMFloatDynamicArray;
      Query:TPasLLMMiniMaxMatrix;
      Key:TPasLLMMiniMaxMatrix;
      Value:TPasLLMMiniMaxMatrix;
      Output:TPasLLMMiniMaxMatrix;
      Gate:TPasLLMMiniMaxMatrix;
      Up:TPasLLMMiniMaxMatrix;
      Down:TPasLLMMiniMaxMatrix;
      Cache:array[0..1] of TPasLLMHeartKV;
     end;
     PPasLLMMiniMaxLayer=^TPasLLMMiniMaxLayer;
     TPasLLMMiniMaxLayers=array of TPasLLMMiniMaxLayer;

     { TPasLLMMiniMaxStack }
     TPasLLMMiniMaxStack=class
      private
       fLayers:TPasLLMMiniMaxLayers;
       fNorm:TPasLLMFloatDynamicArray;
       fOps:TPasLLMCondLayers;
       fMatrices:TObjectList<TPasLLMMiniMaxMatrix>;
       fHistory:TPasLLMHeartDeviceBuffers;
       fKVWidth:TPasLLMInt32;
       fHeadSize:TPasLLMInt32;
       fGlobal:boolean;
       function Block(const aInput,aTable:TPasLLMFloatDynamicArray;var aLayer:TPasLLMMiniMaxLayer;
                      const aPosition,aRows:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aFile:TPasLLMSafeTensorsCheckpoint;const aGlobal:boolean;const aOps:TPasLLMCondLayers;
                          const aLoad:TPasLLMCountProgress);
       destructor Destroy; override;
       function Evaluate(const aInput:TPasLLMFloatDynamicArray;const aPosition:TPasLLMInt32;
                         const aPrompt:TPasLLMCountProgress=nil;const aTotal:TPasLLMInt32=0):TPasLLMFloatDynamicArray;
     end;

function Weight(const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;
                const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
var Axis:TPasLLMInt32;
begin

 result:=aFile.Find(aName);
 if ((not assigned(result)) or (result.DataType<>TPasLLMSafeTensorsDataType.BF16)) or
    (length(result.Shape)<>length(aShape)) then begin
  raise EReadError.Create('Missing or incompatible MiniMax Music 3 weight '+aName);
 end;

 for Axis:=0 to length(aShape)-1 do begin
  if result.Shape[Axis]<>aShape[Axis] then begin
   raise EReadError.Create('Unexpected MiniMax Music 3 weight dimensions '+aName);
  end;
 end;

end;

{ TPasLLMMiniMaxMatrix }

constructor TPasLLMMiniMaxMatrix.Create(const aSource:TPasLLMSafeTensorsTensor;const aFirst,aCount:TPasLLMInt32);
begin

 inherited Create;

 fSource:=aSource;
 fFirst:=aFirst;
 fCount:=aCount;

 // The 32-bit implementation streams one matrix per projection.
 {$ifdef cpu64}
 fPacked:=ReadPacked;
 {$endif}

end;

destructor TPasLLMMiniMaxMatrix.Destroy;
begin
 FreeAndNil(fPacked);
 inherited Destroy;
end;

function TPasLLMMiniMaxMatrix.ReadPacked:TPasLLMTensor;
var Stream:TFileStream;
begin

 result:=TPasLLMTensor.Create(fCount,TPasLLMTensorDataType.BF16);
 try

  // The language-model head needs only its contiguous range of audio rows.
  if fSource.CountElements=fCount then begin
   fSource.ReadData(result.Values);
  end else begin
   Stream:=TFileStream.Create(fSource.SafeTensors.FileName,fmOpenRead or fmShareDenyWrite);
   try
    Stream.Position:=(fSource.SafeTensors.DataStart+fSource.DataOffset)+(TPasLLMInt64(fFirst)*2);
    Stream.ReadBuffer(result.Values^,fCount*2);
   finally
    FreeAndNil(Stream);
   end;
  end;

 except
  FreeAndNil(result);
  raise;
 end;

end;

function TPasLLMMiniMaxMatrix.Apply(const aOps:TPasLLMCondLayers;const aInput:TPasLLMCondTensor;const aOwner:TObject):TPasLLMCondTensor;
var Temporary:TPasLLMTensor;
begin

 if assigned(fPacked) then begin
  result:=aOps.ProjectPacked(aInput,fPacked,aOwner);
 end else begin
  Temporary:=ReadPacked;
  try
   result:=aOps.ProjectPacked(aInput,Temporary,nil);
  finally
   FreeAndNil(Temporary);
  end;
 end;

end;

{ TPasLLMMiniMaxStack }

constructor TPasLLMMiniMaxStack.Create(const aFile:TPasLLMSafeTensorsCheckpoint;const aGlobal:boolean;
                                       const aOps:TPasLLMCondLayers;const aLoad:TPasLLMCountProgress);
var Index,Count,Intermediate,Loaded:TPasLLMInt32;
    Layer:PPasLLMMiniMaxLayer;
    Prefix,Attention,MLP,Output,FinalNorm:string;

 function Matrix(const aName:string;const aOut,aIn:TPasLLMInt32):TPasLLMMiniMaxMatrix;
 begin
  result:=TPasLLMMiniMaxMatrix.Create(Weight(aFile,aName+'.weight',[aOut,aIn]),0,aOut*aIn);
  fMatrices.Add(result);
 end;

begin

 inherited Create;

 fOps:=aOps;
 fMatrices:=TObjectList<TPasLLMMiniMaxMatrix>.Create(true);
 fHistory:=TPasLLMHeartDeviceBuffers.Create(true);
 fGlobal:=aGlobal;

 if fGlobal then begin
  Count:=GlobalLayers;
  Intermediate:=12288;
  fKVWidth:=1024;
  fHeadSize:=128;
  Loaded:=0;
  FinalNorm:='model.norm.weight';
 end else begin
  Count:=DepthLayers;
  Intermediate:=6144;
  fKVWidth:=Width;
  fHeadSize:=256;
  Loaded:=GlobalLayers;
  FinalNorm:='norm.weight';
 end;

 SetLength(fLayers,Count);
 for Index:=0 to Count-1 do begin

  Layer:=@fLayers[Index];
  Prefix:=('layers.'+IntToStr(Index))+'.';
  if fGlobal then begin
   Prefix:='model.'+Prefix;
   Attention:=Prefix+'self_attn.';
   MLP:=Prefix+'mlp.';
   Output:=Attention+'o_proj';

   Layer^.QNorm:=Weight(aFile,Attention+'q_norm.weight',[fHeadSize]).ReadAsFloats;
   Layer^.KNorm:=Weight(aFile,Attention+'k_norm.weight',[fHeadSize]).ReadAsFloats;
   Layer^.Query:=Matrix(Attention+'q_proj',Width,Width);
   Layer^.Key:=Matrix(Attention+'k_proj',fKVWidth,Width);
   Layer^.Value:=Matrix(Attention+'v_proj',fKVWidth,Width);
  end else begin
   Attention:=Prefix+'attn.to_';
   MLP:=Prefix;
   Output:=Attention+'out';

   Layer^.Query:=Matrix(Attention+'q',Width,Width);
   Layer^.Key:=Matrix(Attention+'k',fKVWidth,Width);
   Layer^.Value:=Matrix(Attention+'v',fKVWidth,Width);
  end;

  Layer^.InputNorm:=Weight(aFile,Prefix+'input_layernorm.weight',[Width]).ReadAsFloats;
  Layer^.PostNorm:=Weight(aFile,Prefix+'post_attention_layernorm.weight',[Width]).ReadAsFloats;
  Layer^.Output:=Matrix(Output,Width,Width);
  Layer^.Gate:=Matrix(MLP+'gate_proj',Intermediate,Width);
  Layer^.Up:=Matrix(MLP+'up_proj',Intermediate,Width);
  Layer^.Down:=Matrix(MLP+'down_proj',Width,Intermediate);

  if assigned(aLoad) then begin
   aLoad((Loaded+Index)+1,GlobalLayers+DepthLayers);
  end;

 end;

 fNorm:=Weight(aFile,FinalNorm,[Width]).ReadAsFloats;

end;

destructor TPasLLMMiniMaxStack.Destroy;
begin

 if assigned(fOps) then begin
  fOps.ReleasePacked(self);
 end;

 FreeAndNil(fHistory);
 FreeAndNil(fMatrices);
 inherited Destroy;

end;

function TPasLLMMiniMaxStack.Block(const aInput,aTable:TPasLLMFloatDynamicArray;var aLayer:TPasLLMMiniMaxLayer;
                             const aPosition,aRows:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Input,Norm,Q,K,V,Table,Residual,Gate,Up:TPasLLMCondTensor;
    Queries,Keys,Values,Attended,BranchQuery,BranchOutput:TPasLLMFloatDynamicArray;
    Branch,Used,Capacity,Chunk,Offset:TPasLLMInt32;
    Cache:PPasLLMHeartKV;
begin

 // Both guidance branches project together. Only the global stack applies head RMSNorm and RoPE.
 fOps.BeginLayer;
 try
  Input:=fOps.Load(aInput,Width);
  Norm:=fOps.Norm(Input,fOps.Load(aLayer.InputNorm,Width));
  Q:=aLayer.Query.Apply(fOps,Norm,self);
  K:=aLayer.Key.Apply(fOps,Norm,self);
  V:=aLayer.Value.Apply(fOps,Norm,self);

  if fGlobal then begin
   Table:=fOps.Load(aTable,fHeadSize);
   Q:=fOps.Rotate(fOps.Norm(Q,fOps.Load(aLayer.QNorm,fHeadSize)),Table);
   K:=fOps.Rotate(fOps.Norm(K,fOps.Load(aLayer.KNorm,fHeadSize)),Table);
  end;

  Queries:=fOps.Read(Q);
  Keys:=fOps.Read(K);
  Values:=fOps.Read(V);
 finally
  fOps.EndLayer;
 end;

 // Each branch attends only to its own history, including its newly appended rows.
 SetLength(Attended,length(Queries));
 Used:=aPosition+aRows;
 Chunk:=aRows*fKVWidth;
 Offset:=aPosition*fKVWidth;

 for Branch:=0 to 1 do begin

  Cache:=@aLayer.Cache[Branch];
  Capacity:=length(Cache^.Keys) div fKVWidth;
  if Capacity<Used then begin
   if fGlobal then begin
    Capacity:=max(Used,max(32,Capacity+(Capacity div 2)));
   end else begin
    Capacity:=8;
   end;
   SetLength(Cache^.Keys,Capacity*fKVWidth);
   SetLength(Cache^.Values,Capacity*fKVWidth);
  end;

  Move(Keys[Branch*Chunk],Cache^.Keys[Offset],Chunk*SizeOf(TPasLLMFloat));
  Move(Values[Branch*Chunk],Cache^.Values[Offset],Chunk*SizeOf(TPasLLMFloat));
  BranchQuery:=copy(Queries,(Branch*aRows)*Width,aRows*Width);

  if fOps is TPasLLMCondLayersGPU then begin
   BranchOutput:=HeartCachedAttention(TPasLLMCondLayersGPU(fOps),BranchQuery,Width,fKVWidth,fHeadSize,
                                      aPosition,aRows,Cache^,fHistory);
  end else begin
   BranchOutput:=HeartAttention(BranchQuery,Cache^.Keys,Cache^.Values,Width,fKVWidth,fHeadSize,Used,aPosition,true);
  end;

  Move(BranchOutput[0],Attended[(Branch*aRows)*Width],length(BranchOutput)*SizeOf(TPasLLMFloat));

 end;

 // Apply the attention residual and gated feed-forward residual.
 fOps.BeginLayer;
 try
  Input:=fOps.Load(aInput,Width);
  Residual:=fOps.Combine(Input,aLayer.Output.Apply(fOps,fOps.Load(Attended,Width),self),false);
  Norm:=fOps.Norm(Residual,fOps.Load(aLayer.PostNorm,Width));
  Gate:=aLayer.Gate.Apply(fOps,Norm,self);
  Up:=aLayer.Up.Apply(fOps,Norm,self);
  result:=fOps.Read(fOps.Combine(Residual,aLayer.Down.Apply(fOps,fOps.Combine(Gate,Up,true),self),false));
 finally
  fOps.EndLayer;
 end;

end;

function TPasLLMMiniMaxStack.Evaluate(const aInput:TPasLLMFloatDynamicArray;const aPosition:TPasLLMInt32;
                                const aPrompt:TPasLLMCountProgress;const aTotal:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Hidden,Table,Last:TPasLLMFloatDynamicArray;
    Rows,Index,Branch:TPasLLMInt32;
begin

 Rows:=length(aInput) div (2*Width);
 Hidden:=aInput;

 if fGlobal then begin

  SetLength(Table,(Rows*2)*fHeadSize);
  for Index:=0 to Rows-1 do begin
   CachedRoPEPrepare(@Table[Index*fHeadSize],fHeadSize,aPosition+Index,1000000.0,fHeadSize);
  end;

  Move(Table[0],Table[Rows*fHeadSize],(Rows*fHeadSize)*SizeOf(TPasLLMFloat));

 end;

 for Index:=0 to length(fLayers)-1 do begin
  Hidden:=Block(Hidden,Table,fLayers[Index],aPosition,Rows);
  if assigned(aPrompt) then begin
   aPrompt((aPosition*GlobalLayers)+((Index+1)*Rows),aTotal*GlobalLayers);
  end;
 end;

 // Only the final token of each branch feeds a prediction head.
 SetLength(Last,2*Width);
 for Branch:=0 to 1 do begin
  Move(Hidden[(((Branch+1)*Rows)-1)*Width],Last[Branch*Width],Width*SizeOf(TPasLLMFloat));
 end;

 result:=HeartNorm(Last,fNorm);

end;

// Return the inclusive top-k cutoff, retaining ties in the caller.
function Threshold(const aValues:TPasLLMFloatDynamicArray;const aCount:TPasLLMInt32):TPasLLMFloat;
var Best:array[0..TopK-1] of TPasLLMFloat;
    Index,Slot:TPasLLMInt32;
    Value:TPasLLMFloat;
begin

 for Slot:=0 to TopK-1 do begin
  Best[Slot]:=-MaxSingle;
 end;

 for Index:=0 to aCount-1 do begin

  Value:=aValues[Index];
  if Value<=Best[TopK-1] then begin
   continue;
  end;

  Slot:=TopK-1;
  while (Slot>0) and (Value>Best[Slot-1]) do begin
   Best[Slot]:=Best[Slot-1];
   dec(Slot);
  end;
  Best[Slot]:=Value;

 end;

 result:=Best[TopK-1];

end;

function PasLLMMiniMaxSample(const aLogits:TPasLLMFloatDynamicArray;const aGlobal:boolean;
                             var aState:TPasLLMUInt64):TPasLLMInt32;
var Guided:TPasLLMFloatDynamicArray;
    Index,Count:TPasLLMInt32;
    Cutoff,Maximum:TPasLLMFloat;
    Sum,Draw:TPasLLMDouble;
begin

 if (length(aLogits)<2) or ((length(aLogits) and 1)<>0) then begin
  raise EArgumentException.Create('MiniMax guidance requires two logit rows of equal width');
 end;

 Count:=length(aLogits) div 2;
 SetLength(Guided,Count);

 // The reserved tokens between EOS and the audio vocabulary never enter the distribution.
 for Index:=0 to Count-1 do begin
  if (aGlobal and (Index>0)) and (Index<(TokenOffset-EndToken)) then begin
   Guided[Index]:=-MaxSingle;
  end else begin
   Guided[Index]:=aLogits[Index];
  end;
 end;

 Cutoff:=-MaxSingle;
 if aGlobal then begin
  Cutoff:=Threshold(Guided,Count);
 end;

 Maximum:=-MaxSingle;
 for Index:=0 to Count-1 do begin
  if (Guided[Index]<Cutoff) or (Guided[Index]=-MaxSingle) then begin
   Guided[Index]:=-MaxSingle;
  end else begin
   Guided[Index]:=aLogits[Count+Index]+(1.5*(Guided[Index]-aLogits[Count+Index]));
   Maximum:=max(Maximum,Guided[Index]);
  end;
 end;

 // Draw from the guided top-k distribution in ascending vocabulary order.
 Cutoff:=Threshold(Guided,Count);
 Sum:=0.0;
 for Index:=0 to Count-1 do begin
  if Guided[Index]>=Cutoff then begin
   Sum:=Sum+exp(TPasLLMDouble(Guided[Index]-Maximum));
  end;
 end;

 Draw:=PasLLMNextUniform(aState)*Sum;
 result:=0;
 for Index:=0 to Count-1 do begin
  if Guided[Index]>=Cutoff then begin
   result:=Index;
   Draw:=Draw-exp(TPasLLMDouble(Guided[Index]-Maximum));
   if Draw<=0.0 then begin
    break;
   end;
  end;
 end;

 if aGlobal then begin
  inc(result,EndToken);
 end;

end;

function Project(const aOps:TPasLLMCondLayers;const aMatrix:TPasLLMMiniMaxMatrix;const aInput:TPasLLMFloatDynamicArray;
                 const aOwner:TObject):TPasLLMFloatDynamicArray;
begin

 aOps.BeginLayer;
 try
  result:=aOps.Read(aMatrix.Apply(aOps,aOps.Load(aInput,Width),aOwner));
 finally
  aOps.EndLayer;
 end;

end;

function PasLLMMiniMaxSong(const aRoot:string;const aIDs:TPasLLMInt32DynamicArray;const aFrames:TPasLLMInt32;
                           const aSeed:TPasLLMUInt64;const aPool:TPasMP;const aGPU:TPasLLMBackendVulkan;
                           const aLoad,aPrompt,aProgress:TPasLLMCountProgress;
                           const aTrace:TPasLLMMiniMaxSongTrace):TPasLLMFloatDynamicArray;
var GlobalFile,DepthFile:TPasLLMSafeTensorsCheckpoint;
    Ops:TPasLLMCondLayers;
    GlobalStack,DepthStack:TPasLLMMiniMaxStack;
    GlobalHead,Projection:TPasLLMMiniMaxMatrix;
    DepthHeads:array[1..7] of TPasLLMMiniMaxMatrix;
    Matrices:TObjectList<TPasLLMMiniMaxMatrix>;
    TextEmbeddings,DepthEmbeddings:TPasLLMSafeTensorsTensor;
    Positions,Input,Embedding,Masked,Hidden,Local,Feedback,Frame:TPasLLMFloatDynamicArray;
    Codes:TPasLLMMiniMaxCodes;
    State:TPasLLMUInt64;
    Index,Offset,Row,Rows,Position,Branch,Book,FrameIndex,Completed,Token:TPasLLMInt32;
    Root:string;

 function DepthInput(const aValues:TPasLLMFloatDynamicArray;const aPosition:TPasLLMInt32):TPasLLMFloatDynamicArray;
 var Element:TPasLLMInt32;
 begin

  result:=Project(Ops,Projection,aValues,Matrices);
  for Element:=0 to length(result)-1 do begin
   result[Element]:=result[Element]+Positions[(aPosition*Width)+(Element mod Width)];
  end;

  // Sampled embeddings are shared, while the initial LM hidden states are branch-specific.
  if length(result)=Width then begin
   SetLength(result,2*Width);
   Move(result[0],result[Width],Width*SizeOf(TPasLLMFloat));
  end;

 end;

begin

 result:=nil;
 if ((length(aIDs)=0) or (length(aIDs)>5000)) or ((aFrames<1) or (aFrames>9000)) then begin
  raise EArgumentException.Create('Invalid MiniMax Music 3 prompt length or audio frame count');
 end;

 for Index:=0 to length(aIDs)-1 do begin
  if (aIDs[Index]<0) or (aIDs[Index]>=Vocabulary) then begin
   raise EArgumentException.Create('Invalid MiniMax Music 3 prompt token');
  end;
 end;

 Root:=IncludeTrailingPathDelimiter(aRoot);
 State:=aSeed;
 GlobalFile:=nil;
 DepthFile:=nil;
 GlobalStack:=nil;
 DepthStack:=nil;
 Ops:=nil;
 Matrices:=TObjectList<TPasLLMMiniMaxMatrix>.Create(true);
 try

  if assigned(aGPU) then begin
   Ops:=TPasLLMCondLayersGPU.Create(aGPU,aPool);
  end else begin
   Ops:=TPasLLMCondLayers.Create(aPool);
  end;

  if assigned(aLoad) then begin
   aLoad(0,GlobalLayers+DepthLayers);
  end;

  GlobalFile:=TPasLLMSafeTensorsCheckpoint.Create(Root+'language_model');
  DepthFile:=TPasLLMSafeTensorsCheckpoint.Create(Root+'rvq_depth_decoder/diffusion_pytorch_model.safetensors');
  TextEmbeddings:=Weight(GlobalFile,'model.embed_tokens.weight',[Vocabulary,Width]);
  DepthEmbeddings:=Weight(DepthFile,'audio_embeddings.weight',[7*DepthCount,Width]);
  Positions:=Weight(DepthFile,'pos_embedding.weight',[16,Width]).ReadAsFloats;
  Projection:=TPasLLMMiniMaxMatrix.Create(Weight(DepthFile,'projection.weight',[Width,Width]),0,Width*Width);
  Matrices.Add(Projection);
  GlobalHead:=TPasLLMMiniMaxMatrix.Create(Weight(GlobalFile,'lm_head.weight',[Vocabulary,Width]),
                             EndToken*Width,((TokenOffset-EndToken)+SemanticCount)*Width);
  Matrices.Add(GlobalHead);

  for Book:=1 to 7 do begin
   DepthHeads[Book]:=TPasLLMMiniMaxMatrix.Create(Weight(DepthFile,('audio_heads.'+IntToStr(Book-1))+'.weight',[DepthCount,Width]),
                                                0,Width*DepthCount);
   Matrices.Add(DepthHeads[Book]);
  end;

  GlobalStack:=TPasLLMMiniMaxStack.Create(GlobalFile,true,Ops,aLoad);
  DepthStack:=TPasLLMMiniMaxStack.Create(DepthFile,false,Ops,aLoad);

  // Prefill bounded chunks and retain each branch's global KV cache for the frame loop.
  Position:=0;
  Masked:=TextEmbeddings.ReadAsFloats(TPasLLMInt64(GuidanceToken)*Width,Width);
  if assigned(aPrompt) then begin
   aPrompt(0,length(aIDs)*GlobalLayers);
  end;

  while Position<length(aIDs) do begin

   Rows:=min(PromptChunk,length(aIDs)-Position);
   SetLength(Input,(2*Rows)*Width);
   for Row:=0 to Rows-1 do begin
    Embedding:=TextEmbeddings.ReadAsFloats(TPasLLMInt64(aIDs[Position+Row])*Width,Width);
    Move(Embedding[0],Input[Row*Width],Width*SizeOf(TPasLLMFloat));
    if ((Position+Row)>0) and ((Position+Row)<(length(aIDs)-2)) then begin
     Embedding:=Masked;
    end;
    Move(Embedding[0],Input[(Rows+Row)*Width],Width*SizeOf(TPasLLMFloat));
   end;

   Hidden:=GlobalStack.Evaluate(Input,Position,aPrompt,length(aIDs));
   inc(Position,Rows);

  end;

  SetLength(Frame,FrameWidth);
  Completed:=0;
  if assigned(aProgress) then begin
   aProgress(0,aFrames);
  end;

  for FrameIndex:=0 to aFrames do begin

   Token:=PasLLMMiniMaxSample(Project(Ops,GlobalHead,Hidden,Matrices),true,State);
   if Token=EndToken then begin
    break;
   end;

   Codes[0]:=Token-TokenOffset;
   Move(Hidden[0],Frame[0],Width*SizeOf(TPasLLMFloat));
   DepthStack.Evaluate(DepthInput(Hidden,0),0);
   Embedding:=TextEmbeddings.ReadAsFloats(TPasLLMInt64(Token)*Width,Width);
   Feedback:=copy(Embedding);

   // Decode c1 through c7. Position zero overwrites the preceding frame's local history.
   for Book:=1 to 7 do begin

    Local:=DepthStack.Evaluate(DepthInput(Embedding,Book),Book);
    Move(Local[0],Frame[Book*Width],Width*SizeOf(TPasLLMFloat));
    Codes[Book]:=PasLLMMiniMaxSample(Project(Ops,DepthHeads[Book],Local,Matrices),false,State);

    Embedding:=DepthEmbeddings.ReadAsFloats(TPasLLMInt64(((Book-1)*DepthCount)+Codes[Book])*Width,Width);
    for Index:=0 to Width-1 do begin
     Feedback[Index]:=Feedback[Index]+Embedding[Index];
    end;

   end;

   if assigned(aTrace) then begin
    aTrace(FrameIndex,Codes);
   end;

   // Frame zero advances the audio-start state. Only later frames enter the flow conditioner.
   if FrameIndex>0 then begin

    Offset:=Completed*FrameWidth;
    inc(Completed);
    if length(result)<(Completed*FrameWidth) then begin
     SetLength(result,min(aFrames,max(32,Completed*2))*FrameWidth);
    end;
    Move(Frame[0],result[Offset],FrameWidth*SizeOf(TPasLLMFloat));

    if assigned(aProgress) then begin
     aProgress(Completed,aFrames);
    end;
    if Completed=aFrames then begin
     break;
    end;

   end;

   SetLength(Input,2*Width);
   for Branch:=0 to 1 do begin
    for Index:=0 to Width-1 do begin
     Input[(Branch*Width)+Index]:=Feedback[Index]*0.3535533905932737622;
    end;
   end;

   Hidden:=GlobalStack.Evaluate(Input,Position);
   inc(Position);

  end;

  if Completed=0 then begin
   raise EInvalidOp.Create('MiniMax Music 3 generated zero audio frames');
  end;
  SetLength(result,Completed*FrameWidth);

 finally
  if assigned(Ops) then begin
   Ops.ReleasePacked(Matrices);
  end;
  FreeAndNil(DepthStack);
  FreeAndNil(GlobalStack);
  FreeAndNil(Matrices);
  FreeAndNil(DepthFile);
  FreeAndNil(GlobalFile);
  FreeAndNil(Ops);
 end;

end;

end.
