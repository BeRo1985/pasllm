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
unit PasLLM.Arch.Qwen3.Stack;
{$i PasLLM.inc}

interface

uses SysUtils,Classes,PasMP,PasLLM.Types,PasLLM.Tensor,PasLLM.SafeTensors,PasLLM.Backend,PasLLM.Arch.ACEStep.Condition.Layers;

type TPasLLMCondTrace=procedure(const aName:string;const aRows,aWidth:TPasLLMInt32;
                                const aValues:TPasLLMFloatDynamicArray) of object;

     TPasLLMCondStage=(Project,Block,Norm);

     // Projected keys and values retained between conditioning steps.
     TPasLLMCondCache=record
      Keys:TPasLLMFloatDynamicArray;
      Values:TPasLLMFloatDynamicArray;
     end;
     PPasLLMCondCache=^TPasLLMCondCache;
     // Shared checkpoint access and layer placement for Qwen3-style transformer stacks.
     { TPasLLMQwen3Stack }
     TPasLLMQwen3Stack=class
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
       // Finds the checkpoint parameter and verifies its expected dimensions.
       class function Parameter(const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor; static;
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

implementation

uses Math,PasLLM.Backend.CPU,PasLLM.Arch.ACEStep.VAE.Layers;

// Hidden width of the Qwen3 token embedding table.
const TextWidth=1024;

{ TPasLLMQwen3Stack }

// Open the encoder checkpoint and configure its execution and comparison layers.
constructor TPasLLMQwen3Stack.Create(const aCheckpoint:string;const aLayers,aComparison:TPasLLMCondLayers;const aDeviceLayers:TPasLLMInt32);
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

destructor TPasLLMQwen3Stack.Destroy;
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

// Find the checkpoint parameter and verify its expected dimensions.
class function TPasLLMQwen3Stack.Parameter(const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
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

// Gather the embedding rows for the input token IDs.
function TPasLLMQwen3Stack.Embeddings(const aFile:TPasLLMSafeTensorsCheckpoint;const aStream:TFileStream;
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

procedure TPasLLMQwen3Stack.KeepResidentWeights;
begin
 if not assigned(fResident) then begin
  fResident:=TStringList.Create;
  fResident.Sorted:=true;
  fResident.OwnsObjects:=true;
 end;
end;

function TPasLLMQwen3Stack.ResidentWeight(const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;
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
function TPasLLMQwen3Stack.ExecutionFor(const aIndex,aCount:TPasLLMInt32):TPasLLMCondLayers;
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
function TPasLLMQwen3Stack.Stage(const aExecution:TPasLLMCondLayers;const aFile:TPasLLMSafeTensorsCheckpoint;const aName:string;const aStage:TPasLLMCondStage;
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
function TPasLLMQwen3Stack.Stack(const aFile:TPasLLMSafeTensorsCheckpoint;const aPrefix,aLabel:string;const aInput:TPasLLMFloatDynamicArray;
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

end.
