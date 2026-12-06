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
unit PasLLM.Arch.StableDiffusion.Layers;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Tensor,PasLLM.Backend.GPU,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition.Layers,
     PasLLM.Arch.StableDiffusion.LoRA,PasLLM.Arch.StableDiffusion.Original;

type { TPasLLMStableDiffusionLayers }
     TPasLLMStableDiffusionLayers=class
      protected
       type TFeatureMap=record
             Values:TPasLLMFloatDynamicArray;
             Width:TPasLLMInt32;
             Height:TPasLLMInt32;
             Channels:TPasLLMInt32;
            end;
            TLoRAProjection=record
             Down,Up:TPasLLMFloatDynamicArray;
             Rank:TPasLLMInt32;
             Scale:TPasLLMFloat;
            end;
            PLoRAProjection=^TLoRAProjection;
       var fWeights:TPasLLMSafeTensorsCheckpoint;
           fOriginal:TPasLLMStableDiffusionOriginal;
           fAllowFloat8Weights:boolean;
           fOps:TPasLLMCondLayers;
           fGroups:TPasLLMInt32;
           fLoRA:TPasLLMStableDiffusionLoRA;
           fComponent:string;
           fAdapterLayers:TPasLLMInt32;
       procedure CreateLayers(const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
       procedure OpenWeights(const aDirectory:string;const aBase:string='diffusion_pytorch_model');
       procedure OpenOriginal(const aFile,aComponent:string;const aLayers:TPasLLMInt32=0);
       function FindWeight(const aName:string):TPasLLMSafeTensorsTensor;
       function Parameter(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
       function MappedMatrix(const aName:string;const aTensor:TPasLLMSafeTensorsTensor;const aRows,aWidth:TPasLLMInt32;
                             out aType:TPasLLMTensorDataType):pointer;
       function Product(const aInput,aWeight:TPasLLMFloatDynamicArray;const aDepth:TPasLLMInt32;
                        const aWeightOwner:TObject=nil;const aLoRA:PLoRAProjection=nil;const aMatrix:TPasLLMTensor=nil):TPasLLMFloatDynamicArray;
       function Convolve(const aInput:TFeatureMap;const aName:string;const aChannels,aKernel:TPasLLMInt32;
                         const aStride:TPasLLMInt32=1;const aBiased:boolean=true;
                         const aPadRightBottomOnly:boolean=false;const aBiT:boolean=false):TFeatureMap;
       function Normalize(const aInput:TFeatureMap;const aName:string;const aEpsilon:TPasLLMFloat=1.0e-6):TFeatureMap;
       function RowNorm(const aInput:TFeatureMap;const aName:string;const aEpsilon:TPasLLMFloat=1.0e-5):TFeatureMap;
       function AttentionRows(const aQuery,aKey,aValue:TFeatureMap;const aHeads:TPasLLMInt32;const aCausal:boolean=false;
                              const aRelativeBias:TPasLLMFloatDynamicArray=nil):TFeatureMap;
       class function Upsample(const aInput:TFeatureMap):TFeatureMap; static;
       class function ResizeNearest(const aInput:TFeatureMap;const aWidth,aHeight:TPasLLMInt32):TFeatureMap; static;
      public
       procedure UseLoRA(const aLoRA:TPasLLMStableDiffusionLoRA;const aComponent:string;const aLayersPerBlock:TPasLLMInt32=0);
       destructor Destroy; override;
     end;

function ElementCount(const aWidth,aHeight,aChannels:TPasLLMInt32):TPasLLMInt32;
procedure ApplySiLU(var aValues:TPasLLMFloatDynamicArray);

implementation

uses Classes,SysUtils,Math,PasLLM.Arch.ACEStep.Condition.GPU;

const TileRows=256;

function ElementCount(const aWidth,aHeight,aChannels:TPasLLMInt32):TPasLLMInt32;
var Limit:TPasLLMInt32;
begin

 Limit:=min(TPasLLMInt64(high(TPasLLMInt32)),TPasLLMInt64(high(TPasLLMSizeInt)) div SizeOf(TPasLLMFloat));
 if (aWidth<=0) or (aHeight<=0) or (aChannels<=0) or
    (aWidth>(Limit div aHeight)) or ((aWidth*aHeight)>(Limit div aChannels)) then begin
  raise EArgumentException.Create('Unsupported VAE tensor dimensions');
 end;

 result:=aWidth*aHeight*aChannels;

end;

procedure TPasLLMStableDiffusionLayers.OpenWeights(const aDirectory,aBase:string);
const Variants:array[0..4] of string=('.safetensors','.safetensors.index.json','.fp16.safetensors','.fp16.safetensors.index.json',
                                      '.safetensors.index.fp16.json');
var Index:TPasLLMInt32;
    FileName,Missing:string;
begin

 for Index:=low(Variants) to high(Variants) do begin
  FileName:=IncludeTrailingPathDelimiter(aDirectory)+aBase+Variants[Index];
  if FileExists(FileName) then begin
   try
    fWeights:=TPasLLMSafeTensorsCheckpoint.Create(FileName);
    exit;
   except
    // Some releases install the standard index together with only the fp16 shards.
    on E:EFOpenError do begin
     Missing:=E.Message;
    end;
   end;
  end;
 end;

 raise EFileNotFoundException.Create('Missing Diffusers SafeTensors in '+aDirectory+' '+Missing);

end;

procedure TPasLLMStableDiffusionLayers.OpenOriginal(const aFile,aComponent:string;const aLayers:TPasLLMInt32);
begin

 fWeights:=TPasLLMSafeTensorsCheckpoint.Create(aFile);
 fOriginal:=TPasLLMStableDiffusionOriginal.Create(fWeights,aComponent,aLayers);

end;

function TPasLLMStableDiffusionLayers.FindWeight(const aName:string):TPasLLMSafeTensorsTensor;
begin

 if assigned(fOriginal) then begin
  result:=fOriginal.Resolve(aName).Tensor;
 end else begin
  result:=fWeights.Find(aName);
 end;

end;

procedure TPasLLMStableDiffusionLayers.CreateLayers(const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
begin

 if assigned(aBackend) then begin
  fWeights.MapReadOnly;
  fOps:=TPasLLMCondLayersGPU.Create(aBackend,aPool);
 end else begin
  fOps:=TPasLLMCondLayers.Create(aPool);
 end;

end;

destructor TPasLLMStableDiffusionLayers.Destroy;
begin

 // Device copies use mapped tensor addresses until this checkpoint is closed.
 if (fOps is TPasLLMCondLayersGPU) and assigned(fWeights) then begin
  TPasLLMCondLayersGPU(fOps).ReleasePacked(fWeights);
 end;

 FreeAndNil(fOps);
 FreeAndNil(fOriginal);
 FreeAndNil(fWeights);

 inherited Destroy;

end;

procedure TPasLLMStableDiffusionLayers.UseLoRA(const aLoRA:TPasLLMStableDiffusionLoRA;const aComponent:string;const aLayersPerBlock:TPasLLMInt32);
begin

 fLoRA:=aLoRA;
 fComponent:=aComponent;
 fAdapterLayers:=aLayersPerBlock;

end;

function TPasLLMStableDiffusionLayers.Parameter(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
const FloatWeights=[TPasLLMSafeTensorsDataType.F32,TPasLLMSafeTensorsDataType.BF16,TPasLLMSafeTensorsDataType.F16];
var Tensor:TPasLLMSafeTensorsTensor;
    View:TPasLLMOriginalTensor;
    Index,Row,Column:TPasLLMInt32;
    Dimension,Count:TPasLLMInt64;
    Raw:TPasLLMFloatDynamicArray;
begin

 View:=Default(TPasLLMOriginalTensor);
 View.QKVPart:=-1;
 if assigned(fOriginal) then begin
  View:=fOriginal.Resolve(aName);
  Tensor:=View.Tensor;
 end else begin
  Tensor:=fWeights.Find(aName);
 end;
 if (not assigned(Tensor)) or
    (not ((Tensor.DataType in FloatWeights) or (fAllowFloat8Weights and (Tensor.DataType=TPasLLMSafeTensorsDataType.F8_E4M3)))) or
    (length(Tensor.Shape)<>length(aShape)) or
    (View.Transpose and (length(aShape)<>2)) or
    ((View.QKVPart>=0) and (not (length(aShape) in [1,2]))) then begin
  raise EConvertError.Create('Missing or incompatible diffusion parameter '+aName);
 end;

 for Index:=0 to high(aShape) do begin
  if View.Transpose then begin
   Dimension:=Tensor.Shape[1-Index];
  end else begin
   Dimension:=Tensor.Shape[Index];
  end;
  if (View.QKVPart>=0) and (Index=0) then begin
   if (Dimension mod 3)<>0 then begin
    raise EConvertError.Create('Invalid packed OpenCLIP QKV rows '+aName);
   end;
   Dimension:=Dimension div 3;
  end;
  if Dimension<>aShape[Index] then begin
   raise EConvertError.Create('Invalid diffusion parameter shape '+aName);
  end;
 end;

 if View.QKVPart>=0 then begin
  Count:=Tensor.CountElements div 3;
  result:=Tensor.ReadAsFloats(Count*View.QKVPart,Count);
 end else if View.Transpose then begin
  Raw:=Tensor.ReadAsFloats;
  result:=nil;
  SetLength(result,length(Raw));
  for Row:=0 to aShape[0]-1 do begin
   for Column:=0 to aShape[1]-1 do begin
    result[(Row*aShape[1])+Column]:=Raw[(Column*aShape[0])+Row];
   end;
  end;
 end else begin
  result:=Tensor.ReadAsFloats;
 end;

end;

function TPasLLMStableDiffusionLayers.MappedMatrix(const aName:string;const aTensor:TPasLLMSafeTensorsTensor;
                                                  const aRows,aWidth:TPasLLMInt32;out aType:TPasLLMTensorDataType):pointer;
var Data:pointer;
    View:TPasLLMOriginalTensor;
    Bytes,Elements,Offset,Rows:TPasLLMInt64;
    ElementSize:TPasLLMInt32;
begin

 result:=nil;
 Data:=aTensor.MappedData;
 if not assigned(Data) then begin
  exit;
 end;

 case aTensor.DataType of
  TPasLLMSafeTensorsDataType.F32:begin
   aType:=TPasLLMTensorDataType.F32;
   ElementSize:=SizeOf(TPasLLMFloat);
  end;
  TPasLLMSafeTensorsDataType.BF16:begin
   aType:=TPasLLMTensorDataType.BF16;
   ElementSize:=SizeOf(TPasLLMUInt16);
  end;
  TPasLLMSafeTensorsDataType.F16:begin
   aType:=TPasLLMTensorDataType.F16;
   ElementSize:=SizeOf(TPasLLMUInt16);
  end;
  TPasLLMSafeTensorsDataType.F8_E4M3:begin
   if not fAllowFloat8Weights then begin
    exit;
   end;
   aType:=TPasLLMTensorDataType.F8_E4M3;
   ElementSize:=SizeOf(TPasLLMUInt8);
  end;
  else begin
   exit;
  end;
 end;

 // Original Q, K and V are contiguous thirds of a single matrix.
 Rows:=aRows;
 Elements:=TPasLLMInt64(aRows)*aWidth;
 if (Elements>high(TPasLLMInt32)) or (Elements>(high(TPasLLMSizeInt) div ElementSize)) then begin
  exit;
 end;
 Bytes:=Elements*ElementSize;
 if (Bytes mod SizeOf(TPasLLMUInt32))<>0 then begin
  exit;
 end;

 Offset:=0;
 if assigned(fOriginal) then begin
  View:=fOriginal.Resolve(aName);
  if View.Transpose then begin
   exit;
  end;
  if View.QKVPart>=0 then begin
   Rows:=Rows*3;
   Offset:=View.QKVPart*Bytes;
  end;
 end;

 // The packed kernel reads complete words. Other shapes use the checked floating-point path.
 if (aTensor.Shape[0]<>Rows) or (aTensor.Shape[1]<>aWidth) or
    (aTensor.DataSize<>(Rows*aWidth*ElementSize)) then begin
  exit;
 end;
 result:=pointer(TPasLLMPtrUInt(Data)+TPasLLMPtrUInt(Offset));

end;

function TPasLLMStableDiffusionLayers.Product(const aInput,aWeight:TPasLLMFloatDynamicArray;
                                              const aDepth:TPasLLMInt32;const aWeightOwner:TObject;const aLoRA:PLoRAProjection;
                                              const aMatrix:TPasLLMTensor):TPasLLMFloatDynamicArray;
var Rows,Weights,Projected,Delta:TPasLLMCondTensor;
begin

 fOps.BeginLayer;
 try
  Rows:=fOps.Load(aInput,aDepth);
  if assigned(aMatrix) then begin
   Projected:=fOps.ProjectPacked(Rows,aMatrix,fWeights);
  end else begin
   if assigned(aWeightOwner) and (fOps is TPasLLMCondLayersGPU) then begin
    Weights:=TPasLLMCondLayersGPU(fOps).LoadWeight(aWeight,aDepth,aWeightOwner);
   end else begin
    Weights:=fOps.Load(aWeight,aDepth);
   end;
   Projected:=fOps.Project(Rows,Weights);
  end;
  if assigned(aLoRA) then begin
   Delta:=fOps.Project(Rows,fOps.Load(aLoRA^.Down,aDepth));
   Delta:=fOps.Project(Delta,fOps.Load(aLoRA^.Up,aLoRA^.Rank));
   Projected:=fOps.ScaleAdd(Delta,fOps.Load([aLoRA^.Scale],1),Projected,false);
  end;
  result:=fOps.Read(Projected);
 finally
  fOps.EndLayer;
 end;

end;

function TPasLLMStableDiffusionLayers.Convolve(const aInput:TFeatureMap;const aName:string;const aChannels,aKernel,aStride:TPasLLMInt32;
                                              const aBiased,aPadRightBottomOnly,aBiT:boolean):TFeatureMap;
var Weights,Bias,Columns,Projected:TPasLLMFloatDynamicArray;
    Tensor:TPasLLMSafeTensorsTensor;
    Pair:PPasLLMImageLoRAPair;
    LoRA:TLoRAProjection;
    Adapter:PLoRAProjection;
    Matrix:TPasLLMTensor;
    MatrixType:TPasLLMTensorDataType;
    MatrixData:pointer;
    Depth,Pixels,First,Count,Row,Column,Channel,KernelX,KernelY,X,Y,InputX,InputY,Element,PaddingX,PaddingY:TPasLLMInt32;
    Mean,Variance,Delta,Inverse:TPasLLMDouble;
begin

 result.Width:=((aInput.Width-1) div aStride)+1;
 result.Height:=((aInput.Height-1) div aStride)+1;
 result.Channels:=aChannels;
 SetLength(result.Values,ElementCount(result.Width,result.Height,aChannels));
 Pixels:=result.Width*result.Height;
 Depth:=ElementCount(aInput.Channels,aKernel,aKernel);
 if aPadRightBottomOnly then begin
  PaddingX:=0;
  PaddingY:=0;
 end else if aBiT then begin
  PaddingX:=max(0,((result.Width-1)*aStride)+aKernel-aInput.Width) div 2;
  PaddingY:=max(0,((result.Height-1)*aStride)+aKernel-aInput.Height) div 2;
 end else begin
  PaddingX:=aKernel div 2;
  PaddingY:=PaddingX;
 end;

 // Linear attention projections are stored as matrices, spatial convolutions as OIHW.
 Tensor:=FindWeight(aName+'.weight');
 MatrixData:=nil;
 if (aKernel=1) and assigned(Tensor) and (length(Tensor.Shape)=2) then begin
  if (fOps is TPasLLMCondLayersGPU) and (not aBiT) then begin
   MatrixData:=MappedMatrix(aName+'.weight',Tensor,aChannels,Depth,MatrixType);
  end;
  if not assigned(MatrixData) then begin
   Weights:=Parameter(aName+'.weight',[aChannels,aInput.Channels]);
  end;
 end else begin
  Weights:=Parameter(aName+'.weight',[aChannels,aInput.Channels,aKernel,aKernel]);
 end;
 if aBiased then begin
  Bias:=Parameter(aName+'.bias',[aChannels]);
 end;

 // BiT normalizes each output filter over its input channels and kernel footprint.
 if aBiT then begin
  for Row:=0 to aChannels-1 do begin
   First:=Row*Depth;
   Mean:=0.0;
   for Column:=First to First+Depth-1 do begin
    Mean:=Mean+Weights[Column];
   end;
   Mean:=Mean/Depth;

   Variance:=0.0;
   for Column:=First to First+Depth-1 do begin
    Delta:=Weights[Column]-Mean;
    Variance:=Variance+(Delta*Delta);
   end;
   Inverse:=1.0/sqrt((Variance/Depth)+1.0e-8);
   for Column:=First to First+Depth-1 do begin
    Weights[Column]:=(Weights[Column]-Mean)*Inverse;
   end;
  end;
 end;

 Adapter:=nil;
 if assigned(fLoRA) then begin
  Pair:=fLoRA.Resolve(fComponent,aName,fAdapterLayers,aChannels,aInput.Channels,aKernel);
  if assigned(Pair) and (Pair^.Scale<>0.0) then begin
   LoRA.Down:=Pair^.Down.ReadAsFloats;
   LoRA.Up:=Pair^.Up.ReadAsFloats;
   LoRA.Rank:=Pair^.Down.Shape[0];
   LoRA.Scale:=Pair^.Scale;
   Adapter:=@LoRA;
  end;
 end;

 Matrix:=nil;
 First:=0;
 try
  if assigned(MatrixData) then begin
   Matrix:=TPasLLMTensor.Create(MatrixData,MatrixType,[TPasLLMSizeInt(aChannels)*Depth]);
  end;

  while First<Pixels do begin

   Count:=min(TileRows,Pixels-First);
   if (aKernel=1) and (aStride=1) then begin
    Columns:=copy(aInput.Values,First*Depth,Count*Depth);
   end else begin

    // Limit im2col memory to one tile; preserve the checkpoint's channel-major kernel order.
    SetLength(Columns,ElementCount(Depth,Count,1));
    FillChar(Columns[0],length(Columns)*SizeOf(TPasLLMFloat),0);

    for Row:=0 to Count-1 do begin
     X:=((First+Row) mod result.Width)*aStride;
     Y:=((First+Row) div result.Width)*aStride;
     Element:=Row*Depth;

     for Channel:=0 to aInput.Channels-1 do begin
      for KernelY:=0 to aKernel-1 do begin
       InputY:=Y+KernelY-PaddingY;

       for KernelX:=0 to aKernel-1 do begin
        InputX:=X+KernelX-PaddingX;
        if (InputX>=0) and (InputX<aInput.Width) and (InputY>=0) and (InputY<aInput.Height) then begin
         Columns[Element]:=aInput.Values[((InputY*aInput.Width+InputX)*aInput.Channels)+Channel];
        end;
        inc(Element);
       end;
      end;
     end;
    end;

   end;

   Projected:=Product(Columns,Weights,Depth,self,Adapter,Matrix);
   if aBiased then begin
    for Row:=0 to Count-1 do begin
     for Column:=0 to aChannels-1 do begin
      result.Values[((First+Row)*aChannels)+Column]:=Projected[(Row*aChannels)+Column]+Bias[Column];
     end;
    end;
   end else begin
    Move(Projected[0],result.Values[First*aChannels],length(Projected)*SizeOf(TPasLLMFloat));
   end;

   inc(First,Count);

  end;
 finally
  FreeAndNil(Matrix);
  if fOps is TPasLLMCondLayersGPU then begin
   TPasLLMCondLayersGPU(fOps).ReleasePacked(self);
  end;
 end;

end;

function TPasLLMStableDiffusionLayers.Normalize(const aInput:TFeatureMap;const aName:string;const aEpsilon:TPasLLMFloat):TFeatureMap;
var Gamma,Beta:TPasLLMFloatDynamicArray;
    GroupWidth,Pixels,Group,Row,Channel,Offset:TPasLLMInt32;
    Mean,Variance,Inverse,Delta:TPasLLMDouble;
begin

 result.Width:=aInput.Width;
 result.Height:=aInput.Height;
 result.Channels:=aInput.Channels;
 SetLength(result.Values,length(aInput.Values));

 Gamma:=Parameter(aName+'.weight',[aInput.Channels]);
 Beta:=Parameter(aName+'.bias',[aInput.Channels]);
 Pixels:=aInput.Width*aInput.Height;
 GroupWidth:=aInput.Channels div fGroups;

 for Group:=0 to fGroups-1 do begin

  // GroupNorm shares its statistics across all spatial positions of this group.
  Mean:=0.0;
  for Row:=0 to Pixels-1 do begin
   Offset:=(Row*aInput.Channels)+(Group*GroupWidth);
   for Channel:=0 to GroupWidth-1 do begin
    Mean:=Mean+aInput.Values[Offset+Channel];
   end;
  end;
  Mean:=Mean/(Pixels*GroupWidth);

  Variance:=0.0;
  for Row:=0 to Pixels-1 do begin
   Offset:=(Row*aInput.Channels)+(Group*GroupWidth);
   for Channel:=0 to GroupWidth-1 do begin
    Delta:=aInput.Values[Offset+Channel]-Mean;
    Variance:=Variance+(Delta*Delta);
   end;
  end;
  Inverse:=1.0/sqrt((Variance/(Pixels*GroupWidth))+aEpsilon);

  for Row:=0 to Pixels-1 do begin
   Offset:=Row*aInput.Channels;
   for Channel:=Group*GroupWidth to ((Group+1)*GroupWidth)-1 do begin
    result.Values[Offset+Channel]:=((aInput.Values[Offset+Channel]-Mean)*Inverse*Gamma[Channel])+Beta[Channel];
   end;
  end;

 end;

end;

procedure ApplySiLU(var aValues:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Value:TPasLLMFloat;
begin

 for Index:=0 to length(aValues)-1 do begin
  Value:=aValues[Index];
  if Value<0.0 then begin
   aValues[Index]:=Value*exp(Value)/(1.0+exp(Value));
  end else begin
   aValues[Index]:=Value/(1.0+exp(-Value));
  end;
 end;

end;

function TPasLLMStableDiffusionLayers.RowNorm(const aInput:TFeatureMap;const aName:string;const aEpsilon:TPasLLMFloat):TFeatureMap;
var Gamma,Beta:TPasLLMFloatDynamicArray;
    Row,Column,Offset:TPasLLMInt32;
    Mean,Variance,Delta,Inverse:TPasLLMDouble;
begin

 result.Width:=aInput.Width;
 result.Height:=aInput.Height;
 result.Channels:=aInput.Channels;
 SetLength(result.Values,length(aInput.Values));
 Gamma:=Parameter(aName+'.weight',[aInput.Channels]);
 Beta:=Parameter(aName+'.bias',[aInput.Channels]);

 for Row:=0 to (aInput.Width*aInput.Height)-1 do begin

  Offset:=Row*aInput.Channels;
  Mean:=0.0;
  for Column:=0 to aInput.Channels-1 do begin
   Mean:=Mean+aInput.Values[Offset+Column];
  end;
  Mean:=Mean/aInput.Channels;

  Variance:=0.0;
  for Column:=0 to aInput.Channels-1 do begin
   Delta:=aInput.Values[Offset+Column]-Mean;
   Variance:=Variance+(Delta*Delta);
  end;
  Inverse:=1.0/sqrt((Variance/aInput.Channels)+aEpsilon);

  for Column:=0 to aInput.Channels-1 do begin
   result.Values[Offset+Column]:=(((aInput.Values[Offset+Column]-Mean)*Inverse)*Gamma[Column])+Beta[Column];
  end;

 end;

end;

function TPasLLMStableDiffusionLayers.AttentionRows(const aQuery,aKey,aValue:TFeatureMap;const aHeads:TPasLLMInt32;const aCausal:boolean;
                                                   const aRelativeBias:TPasLLMFloatDynamicArray):TFeatureMap;
var HeadKeys,ValuesT,Queries,Scores,Tile:TPasLLMFloatDynamicArray;
    QDevice,KDevice,VDevice:TPasLLMCondTensor;
    HeadWidth,QRows,KRows,Head,HeadOffset,First,Count,Row,Column,Offset,Used:TPasLLMInt32;
    Scale,Maximum,Total:TPasLLMFloat;
begin

 if (aHeads<=0) or ((aQuery.Channels mod aHeads)<>0) or (aKey.Channels<>aQuery.Channels) or
    (aValue.Channels<>aKey.Channels) or (length(aKey.Values)<>length(aValue.Values)) then begin
  raise EArgumentException.Create('Invalid spatial attention shape');
 end;

 HeadWidth:=aQuery.Channels div aHeads;
 QRows:=aQuery.Width*aQuery.Height;
 KRows:=aKey.Width*aKey.Height;
 result.Width:=aQuery.Width;
 result.Height:=aQuery.Height;
 result.Channels:=aQuery.Channels;

 // The SDXL GPU kernel evaluates all heads together when its float score matrix fits in 16 MiB.
 if (not aCausal) and (length(aRelativeBias)=0) and (HeadWidth=64) and (fOps is TPasLLMCondLayersGPU) and
    (TPasLLMInt64(QRows)*KRows<=4194304) then begin
  fOps.BeginLayer;
  try
   QDevice:=fOps.Load(aQuery.Values,aQuery.Channels);
   KDevice:=fOps.Load(aKey.Values,aKey.Channels);
   VDevice:=fOps.Load(aValue.Values,aValue.Channels);
   result.Values:=fOps.Read(TPasLLMCondLayersGPU(fOps).FullAttention(QDevice,KDevice,VDevice,HeadWidth));
  finally
   fOps.EndLayer;
  end;
  exit;
 end;

 if length(aRelativeBias)>0 then begin
  // T5 learns its dot-product scale through its weights, then adds a relative bias per head.
  if length(aRelativeBias)<>ElementCount(aHeads,QRows,KRows) then begin
   raise EArgumentException.Create('Invalid attention relative bias');
  end;
  Scale:=1.0;
 end else begin
  Scale:=1.0/sqrt(HeadWidth);
 end;
 SetLength(result.Values,length(aQuery.Values));
 SetLength(HeadKeys,ElementCount(KRows,HeadWidth,1));
 SetLength(ValuesT,length(HeadKeys));

 for Head:=0 to aHeads-1 do begin

  // Store the current head's keys and transposed values once for all query tiles.
  HeadOffset:=Head*HeadWidth;
  for Row:=0 to KRows-1 do begin
   Offset:=(Row*aKey.Channels)+HeadOffset;
   Move(aKey.Values[Offset],HeadKeys[Row*HeadWidth],HeadWidth*SizeOf(TPasLLMFloat));

   for Column:=0 to HeadWidth-1 do begin
    ValuesT[(Column*KRows)+Row]:=aValue.Values[Offset+Column];
   end;
  end;

  First:=0;
  try
   while First<QRows do begin

    Count:=min(32,QRows-First);
    SetLength(Queries,ElementCount(Count,HeadWidth,1));
    for Row:=0 to Count-1 do begin
     Offset:=((First+Row)*aQuery.Channels)+HeadOffset;
     Move(aQuery.Values[Offset],Queries[Row*HeadWidth],HeadWidth*SizeOf(TPasLLMFloat));
    end;

    Scores:=Product(Queries,HeadKeys,HeadWidth,self);
    if length(aRelativeBias)>0 then begin
     Offset:=((Head*QRows)+First)*KRows;
     for Column:=0 to high(Scores) do begin
      Scores[Column]:=Scores[Column]+aRelativeBias[Offset+Column];
     end;
    end;
    for Row:=0 to Count-1 do begin
     Offset:=Row*KRows;
     Used:=KRows;
     if aCausal then begin
      Used:=min(Used,(First+Row)+1);
      if Used<KRows then begin
       FillChar(Scores[Offset+Used],(KRows-Used)*SizeOf(TPasLLMFloat),0);
      end;
     end;
     Maximum:=Scores[Offset];
     for Column:=1 to Used-1 do begin
      Maximum:=max(Maximum,Scores[Offset+Column]);
     end;

     Total:=0.0;
     for Column:=0 to Used-1 do begin
      Scores[Offset+Column]:=exp((Scores[Offset+Column]-Maximum)*Scale);
      Total:=Total+Scores[Offset+Column];
     end;
     for Column:=0 to Used-1 do begin
      Scores[Offset+Column]:=Scores[Offset+Column]/Total;
     end;
    end;

    Tile:=Product(Scores,ValuesT,KRows,self);
    for Row:=0 to Count-1 do begin
     Offset:=((First+Row)*result.Channels)+HeadOffset;
     Move(Tile[Row*HeadWidth],result.Values[Offset],HeadWidth*SizeOf(TPasLLMFloat));
    end;
    inc(First,Count);

   end;
  finally
   if fOps is TPasLLMCondLayersGPU then begin
    TPasLLMCondLayersGPU(fOps).ReleasePacked(self);
   end;
  end;

 end;

end;

class function TPasLLMStableDiffusionLayers.Upsample(const aInput:TFeatureMap):TFeatureMap;
begin
 result:=ResizeNearest(aInput,ElementCount(aInput.Width,2,1),ElementCount(aInput.Height,2,1));
end;

class function TPasLLMStableDiffusionLayers.ResizeNearest(const aInput:TFeatureMap;const aWidth,aHeight:TPasLLMInt32):TFeatureMap;
var X,Y,Offset:TPasLLMInt32;
begin

 result.Width:=aWidth;
 result.Height:=aHeight;
 result.Channels:=aInput.Channels;
 SetLength(result.Values,ElementCount(result.Width,result.Height,result.Channels));

 for Y:=0 to result.Height-1 do begin
  for X:=0 to result.Width-1 do begin
   Offset:=((((TPasLLMInt64(Y)*aInput.Height) div aHeight)*aInput.Width)+((TPasLLMInt64(X)*aInput.Width) div aWidth))*aInput.Channels;
   Move(aInput.Values[Offset],result.Values[((Y*result.Width)+X)*result.Channels],aInput.Channels*SizeOf(TPasLLMFloat));
  end;
 end;

end;


end.
