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
unit PasLLM.Arch.ACEStep.Condition;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasMP,PasLLM.Types,PasLLM.Tensor,PasLLM.SafeTensors,PasLLM.Backend,PasLLM.Arch.ACEStep.Condition.Layers;

type TPasLLMCondTrace=procedure(const aName:string;const aRows,aWidth:TPasLLMInt32;
                                const aValues:TPasLLMFloatDynamicArray) of object;

     TPasLLMCondOutput=record
      HiddenStates:TPasLLMFloatDynamicArray;
      AttentionMask:TPasLLMInt32DynamicArray;
      TimbreMask:TPasLLMInt32DynamicArray;
     end;
     PPasLLMCondOutput=^TPasLLMCondOutput;

     TPasLLMCondStage=(Project,Block,Norm);

     // Projected keys and values retained between conditioning steps.
     TPasLLMCondCache=record
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
     end;
     PPasLLMCondCache=^TPasLLMCondCache;
     // Shared checkpoint access and layer placement for ACE-Step transformers.
     { TPasLLMACEStepTransformer }
     TPasLLMACEStepTransformer=class
      private
       fEncoder:TPasLLMSafeTensorsCheckpoint;
       fLayers:TPasLLMCondLayers;
       fComparison:TPasLLMCondLayers;
       fHostLayers:TPasLLMCondLayers;
       fDeviceLayers:TPasLLMInt32;
       fLock:TPasMPCriticalSection;
       // The packed BF16 projection weights read once, by name; nil while the model reads them for each pass.
       fResident:TStringList;
      protected
       // Keeps each BF16 projection weight packed after its first read, for models which run many passes.
       procedure KeepResidentWeights;
       // The packed weight of the named projection, read on first use; nil where weights are not kept or are
       // not stored as BF16.
       function ResidentWeight(const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;
                               const aOutputs,aInputs:TPasLLMInt32):TPasLLMTensor;
       property EncoderFile:TPasLLMSafeTensorsCheckpoint read fEncoder;
       property Execution:TPasLLMCondLayers read fLayers;
       property Comparison:TPasLLMCondLayers read fComparison;
       property ModelLock:TPasMPCriticalSection read fLock;
       function Embeddings(const aFile:TPasLLMSafeTensorsCheckpoint;const aStream:TFileStream;
                           const aIDs:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
       function Stack(const aFile:TPasLLMSafeTensorsCheckpoint;const aPrefix,aLabel:string;const aInput:TPasLLMFloatDynamicArray;
                      const aWidth,aLayers:TPasLLMInt32;const aMask:TPasLLMInt32DynamicArray;
                      const aCausal:boolean;const aTrace:TPasLLMCondTrace;const aWindow:TPasLLMInt32=0):TPasLLMFloatDynamicArray;
       function ExecutionFor(const aIndex,aCount:TPasLLMInt32):TPasLLMCondLayers;
       function Stage(const aExecution:TPasLLMCondLayers;const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;const aStage:TPasLLMCondStage;
                      const aInput,aTable:TPasLLMFloatDynamicArray;const aWidth,aOutputs:TPasLLMInt32;
                      const aMask:TPasLLMInt32DynamicArray;const aCausal:boolean;const aRadius:TPasLLMInt32;
                      const aWindow:TPasLLMInt32=0;const aCache:PPasLLMCondCache=nil;const aBatch:TPasLLMInt32=1):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aCheckpoint:string;const aLayers,aComparison:TPasLLMCondLayers;const aDeviceLayers:TPasLLMInt32);
       destructor Destroy; override;
     end;

     // Builds lyric, caption and timbre conditioning for the diffusion decoder.
     { TPasLLMACEStepCondition }
     TPasLLMACEStepCondition=class(TPasLLMACEStepTransformer)
      private
       fText:TPasLLMSafeTensorsCheckpoint;
       fEmbeddingStream:TFileStream;
       fTimbrePoolingToken:boolean;
      public
       // Takes ownership of the execution layers and the optional independent CPU comparison layers.
       constructor Create(const aTextFile,aEncoderFile:string;const aLayers:TPasLLMCondLayers;const aComparison:TPasLLMCondLayers=nil;
                          const aDeviceLayers:TPasLLMInt32=TPasLLMOffload.AllLayers);
       destructor Destroy; override;
       // Each reference is a frame-major sequence of 64-channel acoustic latents for the same song.
       function Encode(const aCaptionIDs,aCaptionMask,aLyricIDs,aLyricMask:TPasLLMInt32DynamicArray;
                       const aReferences:TPasLLMFloatDynamicArrayDynamicArray;const aTrace:TPasLLMCondTrace=nil):TPasLLMCondOutput;
       function EncodeStates(const aCaption,aLyrics:TPasLLMFloatDynamicArray;const aCaptionMask,aLyricMask:TPasLLMInt32DynamicArray;
                             const aReferences:TPasLLMFloatDynamicArrayDynamicArray;const aTrace:TPasLLMCondTrace=nil):TPasLLMCondOutput;
       class function ContextLatents(const aSource:TPasLLMFloatDynamicArray;
                                     const aChunkMask:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray; static;
     end;

implementation

uses Math,PasLLM.Backend.CPU,PasLLM.Arch.ACEStep.VAE.Layers;

// Hidden dimensions of the text, lyric and timbre encoders.
const TextWidth=1024;
      EncoderWidth=2048;

// Verify the attention mask matches the expected sequence.
procedure CheckMask(const aMask:TPasLLMInt32DynamicArray;const aRows:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin

 if length(aMask)<>aRows then begin
  raise EArgumentException.Create('Conditioning mask length mismatch');
 end;

 // Check every position before using the mask as a binary selector.
 for Index:=0 to aRows-1 do begin
  if (aMask[Index]<>0) and (aMask[Index]<>1) then begin
   raise EArgumentException.Create('Conditioning mask must be binary');
  end;
 end;

end;

// Find the checkpoint parameter and verify its expected dimensions.
function Parameter(const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
var Index:TPasLLMInt32;
begin

 result:=aFile.Find(aName);

 if ((not assigned(result)) or (length(result.Shape)<>length(aShape))) or
    (not (result.DataType in [TPasLLMSafeTensorsDataType.BF16,TPasLLMSafeTensorsDataType.F16,TPasLLMSafeTensorsDataType.F32])) then begin
  raise EArgumentException.Create('Invalid conditioning weight '+aName);
 end;

 // Validate the fixed dimensions and allow the requested variable axes.
 for Index:=0 to length(aShape)-1 do begin
  if (result.Shape[Index]<>aShape[Index]) and (aShape[Index]<>(-1)) then begin
   raise EArgumentException.Create('Invalid conditioning weight shape '+aName);
  end;
 end;

end;

{ TPasLLMACEStepTransformer }

// Open the encoder checkpoint and configure its execution and comparison layers.
constructor TPasLLMACEStepTransformer.Create(const aCheckpoint:string;const aLayers,aComparison:TPasLLMCondLayers;const aDeviceLayers:TPasLLMInt32);
begin

 inherited Create;
 fLayers:=aLayers;

 if assigned(fLayers) and (aComparison=fLayers) then begin
  raise EArgumentException.Create('Conditioning comparison needs independent execution layers');
 end;

 fComparison:=aComparison;

 if not assigned(fLayers) then begin
  raise EArgumentException.Create('Missing conditioning layers');
 end;

 // Reuse the CPU comparison layers for host-owned blocks whenever they are present.
 fDeviceLayers:=aDeviceLayers;

 if (aDeviceLayers<>TPasLLMOffload.AllLayers) and (not assigned(fComparison)) then begin
  fHostLayers:=TPasLLMCondLayers.Create(aLayers.Pool);
 end;

 // Serialize model runs that read the same weight streams.
 fLock:=TPasMPCriticalSection.Create;
 fEncoder:=TPasLLMSafeTensorsCheckpoint.Create(aCheckpoint);

end;

destructor TPasLLMACEStepTransformer.Destroy;
begin

 // Device copies of the kept weights go before the weights themselves.
 if assigned(fResident) then begin
  if assigned(fLayers) then begin
   fLayers.ReleasePacked(self);
  end;
  if assigned(fComparison) then begin
   fComparison.ReleasePacked(self);
  end;
  if assigned(fHostLayers) then begin
   fHostLayers.ReleasePacked(self);
  end;
  FreeAndNil(fResident);
 end;

 FreeAndNil(fEncoder);
 FreeAndNil(fHostLayers);
 FreeAndNil(fComparison);
 FreeAndNil(fLayers);
 FreeAndNil(fLock);
 inherited Destroy;
end;

{ TPasLLMACEStepCondition }

// Open the text weights and choose the timbre pooling layout from the checkpoint.
constructor TPasLLMACEStepCondition.Create(const aTextFile,aEncoderFile:string;const aLayers:TPasLLMCondLayers;
                                           const aComparison:TPasLLMCondLayers;const aDeviceLayers:TPasLLMInt32);
var DecoderNorm:TPasLLMSafeTensorsTensor;
begin

 inherited Create(aEncoderFile,aLayers,aComparison,aDeviceLayers);

 // Both checkpoints store a special token. Only the XL architecture uses it when pooling timbre.
 DecoderNorm:=fEncoder.Find('decoder.norm_out.weight');
 fTimbrePoolingToken:=(assigned(DecoderNorm) and (length(DecoderNorm.Shape)=1)) and (DecoderNorm.Shape[0]=2560);

 // A caller supplying text states directly can omit the separate embedding checkpoint.
 if aTextFile<>'' then begin
  fText:=TPasLLMSafeTensorsCheckpoint.Create(aTextFile);
  fEmbeddingStream:=TFileStream.Create(Parameter(fText,'embed_tokens.weight',[-1,TextWidth]).SafeTensors.FileName,fmOpenRead or fmShareDenyWrite);
 end;

end;

destructor TPasLLMACEStepCondition.Destroy;
begin
 FreeAndNil(fEmbeddingStream);
 FreeAndNil(fText);
 inherited Destroy;
end;

// Gather the embedding rows for the input token IDs.
function TPasLLMACEStepTransformer.Embeddings(const aFile:TPasLLMSafeTensorsCheckpoint;const aStream:TFileStream;
                                              const aIDs:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
var Tensor:TPasLLMSafeTensorsTensor;
    Storage:TPasLLMVAEStorage;
    Row:TPasLLMFloatDynamicArray;
    Index,RowBytes:TPasLLMInt32;
    Target:PPasLLMFloat;
begin

 result:=nil;
 SetLength(result,CondCount(length(aIDs),TextWidth));
 Tensor:=Parameter(aFile,'embed_tokens.weight',[-1,TextWidth]);
 Storage:=Default(TPasLLMVAEStorage);
 Storage.Format:=Tensor.DataType;
 RowBytes:=TextWidth*TPasLLMSafeTensors.DataTypeSize(Storage.Format);

 if ((Tensor.DataOffset<0) or ((Tensor.DataSize mod RowBytes)<>0)) or
    (Tensor.Shape[0]<>(Tensor.DataSize div RowBytes)) then begin
  raise EArgumentException.Create('Invalid embedding table size');
 end;

 SetLength(Storage.Words,TextWidth);

 for Index:=0 to length(aIDs)-1 do begin

  if (aIDs[Index]<0) or (aIDs[Index]>=Tensor.Shape[0]) then begin
   raise EArgumentException.Create('Token outside the Qwen3 embedding table');
  end;

  aStream.Position:=(Tensor.SafeTensors.DataStart+Tensor.DataOffset)+(TPasLLMInt64(aIDs[Index])*RowBytes);
  Target:=@result[TPasLLMSizeInt(Index)*TextWidth];

  if Storage.Format=TPasLLMSafeTensorsDataType.F32 then begin
   aStream.ReadBuffer(Target^,RowBytes);
  end else begin
   aStream.ReadBuffer(Storage.Words[0],RowBytes);
   Row:=Storage.Expand;
   Move(Row[0],Target^,TextWidth*SizeOf(TPasLLMFloat));
  end;

 end;

end;

procedure TPasLLMACEStepTransformer.KeepResidentWeights;
begin
 if not assigned(fResident) then begin
  fResident:=TStringList.Create;
  fResident.Sorted:=true;
  fResident.OwnsObjects:=true;
 end;
end;

function TPasLLMACEStepTransformer.ResidentWeight(const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;
                                                  const aOutputs,aInputs:TPasLLMInt32):TPasLLMTensor;
var Source:TPasLLMSafeTensorsTensor;
    Index:TPasLLMInt32;
begin

 result:=nil;
 if not assigned(fResident) then begin
  exit;
 end;

 if fResident.Find(aName,Index) then begin
  result:=TPasLLMTensor(fResident.Objects[Index]);
  exit;
 end;

 // Only BF16 weights stay packed; others keep the converting read of each pass.
 Source:=Parameter(aFile,aName,[aOutputs,aInputs]);
 if Source.DataType<>TPasLLMSafeTensorsDataType.BF16 then begin
  exit;
 end;
 if Source.DataSize<>((TPasLLMInt64(aOutputs)*aInputs)*SizeOf(TPasLLMUInt16)) then begin
  raise EArgumentException.Create('Invalid packed projection size '+aName);
 end;

 if assigned(Source.MappedData()) then begin
  result:=TPasLLMTensor.Create(Source.MappedData(),TPasLLMTensorDataType.BF16,[CondCount(aOutputs,aInputs)]);
 end else begin
  result:=TPasLLMTensor.Create(CondCount(aOutputs,aInputs),TPasLLMTensorDataType.BF16);
  Source.ReadData(result.Values);
 end;
 fResident.AddObject(aName,result);

end;

// Select the execution layers before loading any of the block's parameters.
function TPasLLMACEStepTransformer.ExecutionFor(const aIndex,aCount:TPasLLMInt32):TPasLLMCondLayers;
begin
 if TPasLLMOffload.UsesDevice(aIndex,aCount,fDeviceLayers) then begin
  result:=fLayers;
 end else if assigned(fComparison) then begin
  result:=fComparison;
 end else begin
  result:=fHostLayers;
 end;
end;

// Execute a transformer stage on the selected layers and optionally compare its output.
function TPasLLMACEStepTransformer.Stage(const aExecution:TPasLLMCondLayers;const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;const aStage:TPasLLMCondStage;
                                       const aInput,aTable:TPasLLMFloatDynamicArray;const aWidth,aOutputs:TPasLLMInt32;
                                       const aMask:TPasLLMInt32DynamicArray;const aCausal:boolean;const aRadius,aWindow:TPasLLMInt32;
                                       const aCache:PPasLLMCondCache;const aBatch:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Reference:TPasLLMFloatDynamicArray;
    Computed,Compared:TPasLLMCondCache;
    Index:TPasLLMSizeInt;
    Delta,ErrorSum,ReferenceSum:TPasLLMDouble;

 // Evaluate one conditioning stage and optionally capture its projected keys and values.
 function Run(const aOps:TPasLLMCondLayers;out aComputed:TPasLLMCondCache):TPasLLMFloatDynamicArray;
 var Input,Value,Skip,Table,Q,K,V,Gate,Up:TPasLLMCondTensor;
     Hidden:TPasLLMInt32;

  function Weight(const aSuffix:string;const aShape:array of TPasLLMInt32):TPasLLMCondTensor;
  begin
   result:=aOps.Load(Parameter(aFile,aName+aSuffix,aShape).ReadAsFloats,aShape[length(aShape)-1]);
  end;

  function Linear(const aValue:TPasLLMCondTensor;const aSuffix:string;const aColumns:TPasLLMInt32):TPasLLMCondTensor;
  var Resident:TPasLLMTensor;
  begin

   // A model which keeps its weights projects with the packed copy it read once.
   Resident:=ResidentWeight(aFile,(aName+aSuffix)+'.weight',aColumns,aValue.Width);
   if assigned(Resident) then begin
    result:=aOps.ProjectPacked(aValue,Resident,self);
    exit;
   end;

   result:=aOps.Project(aValue,Weight(aSuffix+'.weight',[aColumns,aValue.Width]));

  end;

  // Append the new key or value rows to the cached sequence.
  function AppendCache(const aPast,aCurrent:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
  var Branch:TPasLLMInt32;
      Previous,Added,Offset:TPasLLMSizeInt;
  begin

   if length(aPast)=0 then begin
    result:=aCurrent;
    exit;
   end;

   // Keep each CFG branch contiguous when appending its projected token.
   Previous:=length(aPast) div aBatch;
   Added:=length(aCurrent) div aBatch;
   SetLength(result,length(aPast)+length(aCurrent));

   for Branch:=0 to aBatch-1 do begin
    Offset:=Branch*(Previous+Added);
    Move(aPast[Branch*Previous],result[Offset],Previous*SizeOf(TPasLLMFloat));
    Move(aCurrent[Branch*Added],result[Offset+Previous],Added*SizeOf(TPasLLMFloat));
   end;

  end;

 begin

  aOps.BeginLayer;

  try

   Input:=aOps.Load(aInput,aWidth);

   case aStage of
    TPasLLMCondStage.Project:begin
     Value:=Linear(Input,'',aOutputs);

     if aName<>'encoder.text_projector' then begin
      Value:=aOps.Combine(Value,Weight('.bias',[aOutputs]),false);
     end;
    end;
    TPasLLMCondStage.Norm:begin
     Value:=aOps.Norm(Input,Weight('.weight',[aWidth]));
    end;
    TPasLLMCondStage.Block:begin

     // Normalize each projected query and key head before applying split-half RoPE.
     Table:=aOps.Load(aTable,PasLLMCondHeadDim);
     Value:=aOps.Norm(Input,Weight('.input_layernorm.weight',[aWidth]));
     Q:=Linear(Value,'.self_attn.q_proj',Parameter(aFile,aName+'.self_attn.q_proj.weight',[-1,aWidth]).Shape[0]);
     K:=Linear(Value,'.self_attn.k_proj',8*PasLLMCondHeadDim);
     V:=Linear(Value,'.self_attn.v_proj',8*PasLLMCondHeadDim);
     Q:=aOps.Rotate(aOps.Norm(Q,Weight('.self_attn.q_norm.weight',[PasLLMCondHeadDim])),Table);
     K:=aOps.Rotate(aOps.Norm(K,Weight('.self_attn.k_norm.weight',[PasLLMCondHeadDim])),Table);

     if assigned(aCache) then begin

      aComputed.Keys:=AppendCache(aCache^.Keys,aOps.Read(K));
      aComputed.Values:=AppendCache(aCache^.Values,aOps.Read(V));

      if length(aCache^.Keys)>0 then begin
       K:=aOps.Load(aComputed.Keys,K.Width);
       V:=aOps.Load(aComputed.Values,V.Width);
      end;

     end;

     Value:=aOps.Attend(Q,K,V,aMask,aCausal,aRadius,aWindow,aBatch,assigned(aCache));
     Skip:=aOps.Combine(Input,Linear(Value,'.self_attn.o_proj',aWidth),false);

     // Apply the SwiGLU feed-forward network to the normalized attention residual.
     Value:=aOps.Norm(Skip,Weight('.post_attention_layernorm.weight',[aWidth]));
     Hidden:=Parameter(aFile,aName+'.mlp.gate_proj.weight',[-1,aWidth]).Shape[0];
     Gate:=Linear(Value,'.mlp.gate_proj',Hidden);
     Up:=Linear(Value,'.mlp.up_proj',Hidden);
     Value:=aOps.Combine(Gate,Up,true);
     Value:=aOps.Combine(Skip,Linear(Value,'.mlp.down_proj',aWidth),false);
    end;
    else begin
     raise EArgumentException.Create('Unknown conditioning stage');
    end;
   end;

   result:=aOps.Read(Value);

  finally
   aOps.EndLayer;
  end;

 end;

begin

 result:=Run(aExecution,Computed);

 // Compare device work on the same activations used for the host reference.
 if assigned(fComparison) and (aExecution<>fComparison) then begin

  Reference:=Run(fComparison,Compared);
  ErrorSum:=0.0;
  ReferenceSum:=0.0;

  for Index:=0 to length(result)-1 do begin
   Delta:=TPasLLMDouble(result[Index])-Reference[Index];
   ErrorSum:=ErrorSum+(Delta*Delta);
   ReferenceSum:=ReferenceSum+sqr(TPasLLMDouble(Reference[Index]));
  end;

  if (IsNan(ErrorSum) or IsInfinite(ErrorSum)) or (ErrorSum>(1e-10*max(1e-20,ReferenceSum))) then begin
   raise EInvalidOp.CreateFmt('CPU comparison failed at %s (relative RMS %.9g)',[aName,sqrt(ErrorSum/max(1e-20,ReferenceSum))]);
  end;

 end;

 // Commit only the cache produced by the selected backend once comparison succeeds.
 if assigned(aCache) then begin
  aCache^:=Computed;
 end;

end;

// Apply the transformer stages in order, carrying the hidden states between layers.
function TPasLLMACEStepTransformer.Stack(const aFile:TPasLLMSafeTensorsCheckpoint;const aPrefix,aLabel:string;const aInput:TPasLLMFloatDynamicArray;
                                       const aWidth,aLayers:TPasLLMInt32;const aMask:TPasLLMInt32DynamicArray;
                                       const aCausal:boolean;const aTrace:TPasLLMCondTrace;const aWindow:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Table:TPasLLMFloatDynamicArray;
    Rows,Row,Index,Radius,Position:TPasLLMInt32;
    Name:string;
begin

 Rows:=length(aInput) div aWidth;
 SetLength(Table,CondCount(Rows,PasLLMCondHeadDim));

 for Row:=0 to Rows-1 do begin

  Position:=Row;

  if aWindow>0 then begin
   Position:=Row mod aWindow;
  end;

  CachedRoPEPrepare(@Table[Row*PasLLMCondHeadDim],PasLLMCondHeadDim,Position,1000000.0,PasLLMCondHeadDim);

 end;

 // Place complete attention and feed-forward blocks together.
 result:=aInput;

 for Index:=0 to aLayers-1 do begin

  Name:='layers.'+IntToStr(Index);
  Radius:=0;

  if (not aCausal) and ((Index and 1)=0) then begin
   Radius:=128;
  end;

  result:=Stage(ExecutionFor(Index,aLayers),aFile,aPrefix+Name,TPasLLMCondStage.Block,result,Table,aWidth,aWidth,aMask,aCausal,Radius,aWindow);

  if assigned(aTrace) then begin
   aTrace(aLabel+Name,Rows,aWidth,result);
  end;

 end;

 // Apply the stack's final normalization after the last transformer block.
 result:=Stage(ExecutionFor(-1,aLayers),aFile,aPrefix+'norm',TPasLLMCondStage.Norm,result,nil,aWidth,aWidth,nil,false,0);

 if assigned(aTrace) then begin
  aTrace(aLabel+'norm',Rows,aWidth,result);
 end;

end;

// Construct conditioning states from the caption, lyrics and reference audio.
function TPasLLMACEStepCondition.Encode(const aCaptionIDs,aCaptionMask,aLyricIDs,aLyricMask:TPasLLMInt32DynamicArray;
                                        const aReferences:TPasLLMFloatDynamicArrayDynamicArray;const aTrace:TPasLLMCondTrace):TPasLLMCondOutput;
var Text,Lyrics:TPasLLMFloatDynamicArray;
begin

 if not assigned(fText) then begin
  raise EArgumentException.Create('Token IDs require a Qwen3 embedding checkpoint');
 end;

 CheckMask(aCaptionMask,length(aCaptionIDs));
 CheckMask(aLyricMask,length(aLyricIDs));
 fLock.Acquire;

 try

  Text:=Embeddings(fText,fEmbeddingStream,aCaptionIDs);

  if assigned(aTrace) then begin
   aTrace('caption.text_encoder.embed_tokens',length(aCaptionIDs),TextWidth,Text);
  end;

  Text:=Stack(fText,'','caption.text_encoder.',Text,TextWidth,28,nil,true,aTrace);
  Lyrics:=Embeddings(fText,fEmbeddingStream,aLyricIDs);

  if assigned(aTrace) then begin
   aTrace('text_hidden_states',length(aCaptionIDs),TextWidth,Text);
   aTrace('lyrics.text_encoder.embed_tokens',length(aLyricIDs),TextWidth,Lyrics);
   aTrace('lyric_hidden_states',length(aLyricIDs),TextWidth,Lyrics);
  end;

 finally
  fLock.Release;
 end;

 // Combine the encoded token sequences with the reference audio.
 result:=EncodeStates(Text,Lyrics,aCaptionMask,aLyricMask,aReferences,aTrace);

end;

// Pack lyric, timbre and caption states with their attention masks.
function TPasLLMACEStepCondition.EncodeStates(const aCaption,aLyrics:TPasLLMFloatDynamicArray;const aCaptionMask,aLyricMask:TPasLLMInt32DynamicArray;
                                              const aReferences:TPasLLMFloatDynamicArrayDynamicArray;const aTrace:TPasLLMCondTrace):TPasLLMCondOutput;
var Text,Lyrics,Timbres,Frames,Special:TPasLLMFloatDynamicArray;
    Index,Pass,Written,Rows:TPasLLMInt32;

 procedure Emit(const aName:string;const aValues:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32);
 begin
  if assigned(aTrace) then begin
   aTrace(aName,length(aValues) div aWidth,aWidth,aValues);
  end;
 end;

 function Project(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
 begin
  result:=Stage(ExecutionFor(-1,28),fEncoder,aName,TPasLLMCondStage.Project,aInput,nil,aWidth,EncoderWidth,nil,false,0);
  Emit(aName,result,EncoderWidth);
 end;

 // Copy conditioning rows and their masks into the packed encoder sequence.
 procedure Pack(const aValues:TPasLLMFloatDynamicArray;const aMask:TPasLLMInt32DynamicArray);
 var Row,Valid:TPasLLMInt32;
 begin

  for Row:=0 to (length(aValues) div EncoderWidth)-1 do begin

   Valid:=1;

   if length(aMask)>0 then begin
    Valid:=aMask[Row];
   end;

   if Valid=Pass then begin
    Move(aValues[TPasLLMSizeInt(Row)*EncoderWidth],result.HiddenStates[TPasLLMSizeInt(Written)*EncoderWidth],EncoderWidth*SizeOf(TPasLLMFloat));
    result.AttentionMask[Written]:=Valid;
    inc(Written);
   end;

  end;

 end;

begin

 result:=Default(TPasLLMCondOutput);
 CheckMask(aCaptionMask,length(aCaption) div TextWidth);
 CheckMask(aLyricMask,length(aLyrics) div TextWidth);

 if ((((length(aCaption)=0) or (length(aLyrics)=0)) or ((length(aCaption) mod TextWidth)<>0)) or ((length(aLyrics) mod TextWidth)<>0)) or
    (((TPasLLMInt64(length(aCaptionMask))+length(aLyricMask))+length(aReferences))>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid conditioning sequence lengths');
 end;

 fLock.Acquire;

 try

  Text:=Project('encoder.text_projector',aCaption,TextWidth);
  Lyrics:=Project('encoder.lyric_encoder.embed_tokens',aLyrics,TextWidth);
  Lyrics:=Stack(fEncoder,'encoder.lyric_encoder.','encoder.lyric_encoder.',Lyrics,EncoderWidth,8,aLyricMask,false,aTrace);

  // XL pools a learned token at position zero. Turbo pools the first projected audio frame.
  if fTimbrePoolingToken then begin
   Special:=Parameter(fEncoder,'encoder.timbre_encoder.special_token',[1,1,EncoderWidth]).ReadAsFloats;
  end;

  if length(aReferences)>0 then begin
   SetLength(Timbres,CondCount(length(aReferences),EncoderWidth));
  end;

  SetLength(result.TimbreMask,length(aReferences));

  for Index:=0 to length(aReferences)-1 do begin

   Frames:=Project('encoder.timbre_encoder.embed_tokens',aReferences[Index],64);

   if length(Special)>0 then begin
    Frames:=Concat(Special,Frames);
   end;

   Frames:=Stack(fEncoder,'encoder.timbre_encoder.','encoder.timbre_encoder.',Frames,EncoderWidth,4,nil,false,aTrace);
   Move(Frames[0],Timbres[TPasLLMSizeInt(Index)*EncoderWidth],EncoderWidth*SizeOf(TPasLLMFloat));
   result.TimbreMask[Index]:=1;

  end;

  Emit('encoder.timbre_encoder',Timbres,EncoderWidth);

  // Stable partition preserves branch order among both the valid and the padded tokens.
  Rows:=(length(aCaptionMask)+length(aLyricMask))+length(aReferences);
  SetLength(result.HiddenStates,CondCount(Rows,EncoderWidth));
  SetLength(result.AttentionMask,Rows);
  Written:=0;

  for Pass:=1 downto 0 do begin
   Pack(Lyrics,aLyricMask);
   Pack(Timbres,result.TimbreMask);
   Pack(Text,aCaptionMask);
  end;

 finally
  fLock.Release;
 end;

end;

// Construct the decoder context from the source, mask and latent features.
class function TPasLLMACEStepCondition.ContextLatents(const aSource:TPasLLMFloatDynamicArray;
                                                      const aChunkMask:TPasLLMInt32DynamicArray):TPasLLMFloatDynamicArray;
var Row,Column,Rows:TPasLLMInt32;
    Offset:TPasLLMSizeInt;
begin

 if ((length(aSource) mod 64)<>0) or ((TPasLLMInt64(length(aSource)) div 64)>High(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid acoustic latent dimensions');
 end;

 CheckMask(aChunkMask,length(aSource));
 Rows:=length(aSource) div 64;
 result:=nil;
 SetLength(result,CondCount(Rows,128));

 for Row:=0 to Rows-1 do begin

  Offset:=TPasLLMSizeInt(Row)*128;
  Move(aSource[Offset div 2],result[Offset],64*SizeOf(TPasLLMFloat));

  for Column:=0 to 63 do begin
   result[(Offset+64)+Column]:=aChunkMask[(Offset div 2)+Column];
  end;

 end;

end;

end.
