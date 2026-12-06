(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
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
unit PasLLM.Arch.QwenImage.Layers;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition.Layers;

type TPasLLMQwenImageComponent=class
      protected
       fWeights:TPasLLMSafeTensorsCheckpoint;
       fOps:TPasLLMCondLayers;
       function WideImageAttention(const aQuery,aKey,aValue:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Tensor(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
       function Linear(const aName:string;const aValues:TPasLLMFloatDynamicArray;
                       const aInputs,aOutputs:TPasLLMInt32;const aBias:boolean=true):TPasLLMFloatDynamicArray;
       procedure SiLU(var aValues:TPasLLMFloatDynamicArray);
       function ReadSigmas(const aFileName:string;const aSteps,aRows,aReferenceRows:TPasLLMInt32;
                           const aLayered:boolean;out aTimeScale:TPasLLMFloat;
                           const aOverride:TPasLLMFloatDynamicArray=nil):TPasLLMFloatDynamicArray;
       procedure RMSNorm(var aValues:TPasLLMFloatDynamicArray;const aWeight:TPasLLMFloatDynamicArray;
                         const aEpsilon:TPasLLMFloat=1e-6;const aZeroCentered:boolean=false);
       function RopeFrequencies(const aAxes:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
       procedure Rotate(var aValues:TPasLLMFloatDynamicArray;const aTable:TPasLLMFloatDynamicArray;
                        const aWidth,aHeadSize,aFirstRow:TPasLLMInt32);
       function Attend(const aQuery,aKey,aValue:TPasLLMFloatDynamicArray;const aWidth,aHeadSize:TPasLLMInt32;
                       const aCausal:boolean=false;const aKVWidth:TPasLLMInt32=0):TPasLLMFloatDynamicArray;
      public
       constructor Create(const aDirectory:string;const aOps:TPasLLMCondLayers;const aStem:string='diffusion_pytorch_model');
       destructor Destroy; override;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.Tensor,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.Condition.GPU,PasLLM.Arch.HeartMuLa.Transformer;

constructor TPasLLMQwenImageComponent.Create(const aDirectory:string;const aOps:TPasLLMCondLayers;const aStem:string);
var Path:string;
begin

 inherited Create;

 if not assigned(aOps) then begin
  raise EArgumentNilException.Create('Missing Qwen-Image compute backend');
 end;
 fOps:=aOps;

 Path:=IncludeTrailingPathDelimiter(aDirectory)+aStem+'.safetensors';
 if FileExists(Path+'.index.json') then begin
  Path:=Path+'.index.json';
 end;
 fWeights:=TPasLLMSafeTensorsCheckpoint.Create(Path);
 if fOps is TPasLLMCondLayersGPU then begin
  fWeights.MapReadOnly;
 end;

end;

destructor TPasLLMQwenImageComponent.Destroy;
begin

 // Cached tiles are identified by their address in the checkpoint mapping.
 if assigned(fOps) then begin
  fOps.ReleasePacked(self);
 end;
 FreeAndNil(fWeights);

 inherited Destroy;

end;

function TPasLLMQwenImageComponent.Tensor(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMSafeTensorsTensor;
var Index:TPasLLMInt32;
begin

 result:=fWeights.Find(aName);
 if (not assigned(result)) or (length(result.Shape)<>length(aShape)) then begin
  raise EReadError.Create('Missing or incompatible Qwen-Image tensor '+aName);
 end;

 for Index:=0 to high(aShape) do begin
  if result.Shape[Index]<>aShape[Index] then begin
   raise EReadError.Create('Incorrect Qwen-Image tensor dimensions for '+aName);
  end;
 end;

end;

function TPasLLMQwenImageComponent.Attend(const aQuery,aKey,aValue:TPasLLMFloatDynamicArray;
                                          const aWidth,aHeadSize:TPasLLMInt32;const aCausal:boolean;
                                          const aKVWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var GPU:TPasLLMCondLayersGPU;
    Q,K,V,Output:TPasLLMCondTensor;
    Rows,Queries,Heads,KVWidth:TPasLLMInt32;
begin

 KVWidth:=aKVWidth;
 if KVWidth=0 then begin
  KVWidth:=aWidth;
 end;
 Rows:=length(aKey) div KVWidth;
 Queries:=length(aQuery) div aWidth;
 if (Queries<1) or (Queries>Rows) then begin
  raise EArgumentException.Create('Invalid Qwen-Image attention prefix');
 end;
 if not (fOps is TPasLLMCondLayersGPU) then begin
  result:=HeartAttention(aQuery,aKey,aValue,aWidth,KVWidth,aHeadSize,Rows,Rows-Queries,aCausal);
  exit;
 end;

 if aHeadSize>512 then begin
  if aCausal or (aHeadSize<>aWidth) or (Queries<>Rows) then begin
   raise EArgumentException.Create('Unsupported Qwen-Image wide attention shape');
  end;
  result:=WideImageAttention(aQuery,aKey,aValue,aWidth);
  exit;
 end;
 Heads:=aWidth div aHeadSize;
 GPU:=TPasLLMCondLayersGPU(fOps);
 GPU.BeginLayer;
 try
  Q:=GPU.Load(aQuery,aWidth);
  K:=GPU.Load(aKey,KVWidth);
  V:=GPU.Load(aValue,KVWidth);
  Output:=GPU.Load(aQuery,aWidth);

  // The online softmax consumes the visible prefix without storing a square score matrix.
  GPU.Backend.DispatchKernel('attention',[TPasLLMGPUBuffer(Q.Buffer),TPasLLMGPUBuffer(K.Buffer),
                                         TPasLLMGPUBuffer(V.Buffer),TPasLLMGPUBuffer(Output.Buffer)],
                             ['headDim','queryHeads','keyValueHeads','maximumSequenceLength','columns','position','causal',
                              'qStride','kStride','vStride','yStride'],
                             [aHeadSize,Heads,KVWidth div aHeadSize,Rows,Queries,Rows-Queries,ord(aCausal),aWidth,KVWidth,KVWidth,aWidth],
                             Heads,min(Queries,65535),(aHeadSize+255) div 256);
  result:=GPU.Read(Output);
 finally
  GPU.EndLayer;
 end;

end;

function TPasLLMQwenImageComponent.WideImageAttention(const aQuery,aKey,aValue:TPasLLMFloatDynamicArray;
                                                      const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
const TileElements=1024*1024;
var GPU:TPasLLMCondLayersGPU;
    Q,K,V,Scores:TPasLLMCondTensor;
    Queries,Transposed,Output:TPasLLMFloatDynamicArray;
    Rows,Row,Column,First,Count:TPasLLMInt32;
    Scale:TPasLLMFloat;
begin

 // The 2.1 VAE attends with one head as wide as its entire bottleneck.
 // Transpose V for the projection kernel and compensate for the softmax kernel's 128-wide scaling.
 GPU:=TPasLLMCondLayersGPU(fOps);
 Rows:=length(aKey) div aWidth;
 Scale:=sqrt(128.0/aWidth);
 SetLength(Transposed,length(aValue));
 for Row:=0 to Rows-1 do begin
  for Column:=0 to aWidth-1 do begin
   Transposed[(Column*Rows)+Row]:=aValue[(Row*aWidth)+Column];
  end;
 end;

 result:=nil;
 SetLength(result,length(aQuery));
 First:=0;
 while First<Rows do begin
  Count:=min(Rows-First,max(1,TileElements div max(aWidth,Rows)));
  Queries:=copy(aQuery,First*aWidth,Count*aWidth);
  for Row:=0 to high(Queries) do begin
   Queries[Row]:=Queries[Row]*Scale;
  end;

  GPU.BeginLayer;
  try
   Q:=GPU.Load(Queries,aWidth);
   K:=GPU.Load(aKey,aWidth);
   V:=GPU.Load(Transposed,Rows);
   Scores:=GPU.Project(Q,K);
   GPU.Backend.DispatchKernel('condsoftmax',[TPasLLMGPUBuffer(Scores.Buffer),TPasLLMGPUBuffer(Q.Buffer)],
                              ['rows','keys'],[Count,Rows],min(Count,65535));
   Output:=GPU.Read(GPU.Project(Scores,V));
  finally
   GPU.EndLayer;
  end;

  Move(Output[0],result[First*aWidth],length(Output)*SizeOf(TPasLLMFloat));
  inc(First,Count);
 end;

end;

function TPasLLMQwenImageComponent.Linear(const aName:string;const aValues:TPasLLMFloatDynamicArray;
                                    const aInputs,aOutputs:TPasLLMInt32;const aBias:boolean):TPasLLMFloatDynamicArray;
const SlabElements=4*1024*1024;
var Matrix:TPasLLMSafeTensorsTensor;
    Bias,Product:TPasLLMFloatDynamicArray;
    Mapped:pointer;
    Rows,First,Count,Row,Column,SlabRows:TPasLLMInt32;

 function ProjectSlab:TPasLLMFloatDynamicArray;
 var Offset:TPasLLMInt64;
     Address:pointer;
     Weight:TPasLLMTensor;
 begin

  Offset:=TPasLLMInt64(First)*aInputs;
  if assigned(Mapped) then begin

   Address:=pointer(TPasLLMPtrUInt(Mapped)+(TPasLLMPtrUInt(Offset)*SizeOf(TPasLLMUInt16)));
   Weight:=TPasLLMTensor.Create(Address,TPasLLMTensorDataType.BF16,[CondCount(Count,aInputs)]);
   try
    fOps.BeginLayer;
    try
     result:=fOps.Read(fOps.ProjectPacked(fOps.Load(aValues,aInputs),Weight,self));
    finally
     fOps.EndLayer;
    end;
   finally
    FreeAndNil(Weight);
   end;

  end else begin
   result:=HeartProject(fOps,aValues,Matrix.ReadAsFloats(Offset,TPasLLMInt64(Count)*aInputs),aInputs);
  end;

 end;

begin

 Rows:=length(aValues) div aInputs;
 if (Rows=0) or ((length(aValues) mod aInputs)<>0) or (TPasLLMInt64(Rows)*aOutputs>high(TPasLLMInt32)) then begin
  raise EArgumentException.Create('Invalid Qwen-Image projection '+aName);
 end;
 Matrix:=Tensor(aName+'.weight',[aOutputs,aInputs]);
 Bias:=nil;
 if aBias then begin
  Bias:=Tensor(aName+'.bias',[aOutputs]).ReadAsFloats;
 end;
 result:=nil;
 SetLength(result,Rows*aOutputs);

 // Use bounded packed tiles on the GPU. Other checkpoint representations expand one slab at a time.
 Mapped:=nil;
 if (fOps is TPasLLMCondLayersGPU) and (Matrix.DataType=TPasLLMSafeTensorsDataType.BF16) and
    (not odd(aInputs)) and (Matrix.DataSize=((TPasLLMInt64(aOutputs)*aInputs)*SizeOf(TPasLLMUInt16))) then begin
  Mapped:=Matrix.MappedData;
 end;
 if assigned(Mapped) then begin
  SlabRows:=max(1,(64*1024*1024) div (aInputs*SizeOf(TPasLLMUInt16)));
 end else begin
  SlabRows:=max(1,SlabElements div aInputs);
 end;

 First:=0;
 while First<aOutputs do begin

  Count:=min(aOutputs-First,SlabRows);
  Product:=ProjectSlab;

  for Row:=0 to Rows-1 do begin
   if aBias then begin
    for Column:=0 to Count-1 do begin
     result[((Row*aOutputs)+First)+Column]:=Product[(Row*Count)+Column]+Bias[First+Column];
    end;
   end else begin
    Move(Product[Row*Count],result[(Row*aOutputs)+First],Count*SizeOf(TPasLLMFloat));
   end;
  end;

  inc(First,Count);

 end;

end;

procedure TPasLLMQwenImageComponent.SiLU(var aValues:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Value:PPasLLMFloat;
begin

 for Index:=0 to high(aValues) do begin
  Value:=@aValues[Index];
  if Value^<0 then begin
   Value^:=Value^*exp(Value^)/(1+exp(Value^));
  end else begin
   Value^:=Value^/(1+exp(-Value^));
  end;
 end;

end;

procedure TPasLLMQwenImageComponent.RMSNorm(var aValues:TPasLLMFloatDynamicArray;const aWeight:TPasLLMFloatDynamicArray;
                                            const aEpsilon:TPasLLMFloat;const aZeroCentered:boolean);
var Row,Width,Index,Column:TPasLLMInt32;
    Sum,Scale:TPasLLMDouble;
begin

 Width:=length(aWeight);
 for Row:=0 to (length(aValues) div Width)-1 do begin
  Index:=Row*Width;
  Sum:=0;
  for Column:=0 to Width-1 do begin
   Sum:=Sum+sqr(TPasLLMDouble(aValues[Index+Column]));
  end;

  Scale:=1.0/sqrt((Sum/Width)+aEpsilon);
  for Column:=0 to Width-1 do begin
   aValues[Index+Column]:=(aValues[Index+Column]*Scale)*(ord(aZeroCentered)+aWeight[Column]);
  end;
 end;

end;

function TPasLLMQwenImageComponent.RopeFrequencies(const aAxes:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
var Axis,PairIndex,Offset,Count:TPasLLMInt32;
    Exponent,Period:TPasLLMFloat;
begin

 Count:=0;
 for Axis:=0 to high(aAxes) do begin
  inc(Count,aAxes[Axis] div 2);
 end;
 result:=nil;
 SetLength(result,Count);

 // The original rotary table divides by the positive, FP32-rounded period on each axis.
 Offset:=0;
 for Axis:=0 to high(aAxes) do begin
  for PairIndex:=0 to (aAxes[Axis] div 2)-1 do begin
   Exponent:=(2*PairIndex)/aAxes[Axis];
   Period:=power(10000.0,Exponent);
   result[Offset]:=1.0/Period;
   inc(Offset);
  end;
 end;

end;

procedure TPasLLMQwenImageComponent.Rotate(var aValues:TPasLLMFloatDynamicArray;const aTable:TPasLLMFloatDynamicArray;
                 const aWidth,aHeadSize,aFirstRow:TPasLLMInt32);
var Row,Head,PairIndex,Offset,Wave:TPasLLMInt32;
    EvenValue,OddValue,C,S:TPasLLMFloat;
begin

 for Row:=0 to (length(aValues) div aWidth)-1 do begin
  for Head:=0 to (aWidth div aHeadSize)-1 do begin
   Offset:=(Row*aWidth)+(Head*aHeadSize);
   Wave:=(Row+aFirstRow)*aHeadSize;

   for PairIndex:=0 to (aHeadSize div 2)-1 do begin
    EvenValue:=aValues[Offset];
    OddValue:=aValues[Offset+1];
    C:=aTable[Wave];
    S:=aTable[Wave+1];
    aValues[Offset]:=(EvenValue*C)-(OddValue*S);
    aValues[Offset+1]:=(EvenValue*S)+(OddValue*C);
    inc(Offset,2);
    inc(Wave,2);
   end;
  end;
 end;

end;

function TPasLLMQwenImageComponent.ReadSigmas(const aFileName:string;const aSteps,aRows,aReferenceRows:TPasLLMInt32;
                    const aLayered:boolean;out aTimeScale:TPasLLMFloat;const aOverride:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    First,Last,FirstShift,LastShift,Mu,Factor,Terminal,Sigma,Stretch:TPasLLMDouble;
    Index:TPasLLMInt32;
    ShiftType:string;
begin

 if (aSteps<1) or ((length(aOverride)>0) and (length(aOverride)<>aSteps)) then begin
  raise EArgumentException.Create('Invalid Qwen-Image scheduler steps');
 end;

 Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   if (TPasJSON.GetString(Config.Properties['_class_name'])<>'FlowMatchEulerDiscreteScheduler') or
      TPasJSON.GetBoolean(Config.Properties['stochastic_sampling']) or TPasJSON.GetBoolean(Config.Properties['invert_sigmas']) or
      TPasJSON.GetBoolean(Config.Properties['use_karras_sigmas']) or TPasJSON.GetBoolean(Config.Properties['use_beta_sigmas']) or
      TPasJSON.GetBoolean(Config.Properties['use_exponential_sigmas']) then begin
    raise EReadError.Create('Unsupported Qwen-Image scheduler');
   end;
   aTimeScale:=TPasJSON.GetInt64(Config.Properties['num_train_timesteps'],1000)/1000.0;
   Terminal:=0;
   if Config.Properties['shift_terminal'] is TPasJSONItemNumber then begin
    Terminal:=TPasJSON.GetNumber(Config.Properties['shift_terminal']);
   end;

   if TPasJSON.GetBoolean(Config.Properties['use_dynamic_shifting']) then begin
    // Layered shifts by the size of the reference image. Edit and Base use the target grid.
    if aLayered then begin
     Mu:=sqrt(aReferenceRows/256.0);
    end else begin
     First:=TPasJSON.GetInt64(Config.Properties['base_image_seq_len'],256);
     Last:=TPasJSON.GetInt64(Config.Properties['max_image_seq_len'],4096);
     FirstShift:=TPasJSON.GetNumber(Config.Properties['base_shift'],0.5);
     LastShift:=TPasJSON.GetNumber(Config.Properties['max_shift'],1.15);
     if Last<=First then begin
      raise EReadError.Create('Invalid Qwen-Image scheduler sequence range');
     end;
     Mu:=FirstShift+((aRows-First)*(LastShift-FirstShift)/(Last-First));
    end;

    ShiftType:=TPasJSON.GetString(Config.Properties['time_shift_type'],'exponential');
    if ShiftType='linear' then begin
     Factor:=Mu;
    end else if ShiftType='exponential' then begin
     Factor:=exp(Mu);
    end else begin
     raise EReadError.Create('Invalid Qwen-Image time shift');
    end;
   end else begin
    Factor:=TPasJSON.GetNumber(Config.Properties['shift'],1.0);
   end;
  finally
   FreeAndNil(Root);
  end;
 finally
  FreeAndNil(Stream);
 end;

 if IsNan(Factor) or IsInfinite(Factor) or (Factor<=0) or (Terminal<0) or (Terminal>=1) or (aTimeScale<=0) then begin
  raise EReadError.Create('Invalid Qwen-Image sigma schedule');
 end;
 result:=nil;
 SetLength(result,aSteps+1);
 for Index:=0 to aSteps-1 do begin
  if length(aOverride)>0 then begin
   Sigma:=aOverride[Index];
  end else begin
   Sigma:=(aSteps-Index)/aSteps;
  end;
  result[Index]:=Factor/(Factor+(1.0/Sigma)-1.0);
 end;

 // The final integration interval starts at shift_terminal. A single step goes directly from one to zero.
 if (Terminal>0) and (aSteps>1) then begin
  Stretch:=(1.0-Terminal)/(1.0-result[aSteps-1]);
  for Index:=0 to aSteps-1 do begin
   result[Index]:=1.0-((1.0-result[Index])*Stretch);
  end;
 end;
 result[aSteps]:=0;

end;

end.
