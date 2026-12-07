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
unit PasLLM.Arch.ZImage.Transformer;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Backend.GPU,PasLLM.Arch.ACEStep.Condition.Layers;

type TPasLLMZImageTransformer=class
      private
       fWeights:TPasLLMSafeTensorsCheckpoint;
       fOps:TPasLLMCondLayers;
       fWidth:TPasLLMInt32;
       fChannels:TPasLLMInt32;
       fCaption:TPasLLMInt32;
       fHeadSize:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fRefiners:TPasLLMInt32;
       fAxes:array[0..2] of TPasLLMInt32;
       fLimits:array[0..2] of TPasLLMInt32;
       fTheta:TPasLLMFloat;
       fTimeScale:TPasLLMFloat;
       fEpsilon:TPasLLMFloat;
       fQKNorm:boolean;
       function Weight(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Linear(const aName:string;const aValues:TPasLLMFloatDynamicArray;const aInputs,aOutputs:TPasLLMInt32;
                       const aBias:boolean):TPasLLMFloatDynamicArray;
       function Norm(const aName:string;const aValues:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32;
                     const aEpsilon:TPasLLMFloat):TPasLLMFloatDynamicArray;
       function Rotary(const aRows,aPatches,aColumns,aTextRows:TPasLLMInt32;const aImage:boolean):TPasLLMFloatDynamicArray;
       procedure Block(const aName:string;var aValues:TPasLLMFloatDynamicArray;const aRotary,aTime:TPasLLMFloatDynamicArray);
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP=nil;const aGPU:TPasLLMBackendGPU=nil);
       destructor Destroy; override;
       function Predict(const aLatents,aText:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;
                        const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
       property Channels:TPasLLMInt32 read fChannels;
       property CaptionWidth:TPasLLMInt32 read fCaption;
     end;

implementation

uses SysUtils,Classes,Math,PasJSON,PasLLM.Tensor,PasLLM.Image,PasLLM.Arch.ACEStep.Condition.GPU,PasLLM.Arch.HeartMuLa.Transformer;

constructor TPasLLMZImageTransformer.Create(const aDirectory:string;const aPool:TPasMP;const aGPU:TPasLLMBackendGPU);
var Directory,Weights:string;
    Stream:TFileStream;
    Item:TPasJSONItem;
    Config:TPasJSONItemObject;
    Heads,Axis:TPasLLMInt32;

 function ReadSize(const aName:string;const aDefault:TPasLLMInt32):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin
  Value:=TPasJSON.GetInt64(Config.Properties[aName],aDefault);
  if (Value<=0) or (Value>65536) then begin
   raise EReadError.Create('Invalid Z-Image configuration field '+aName);
  end;
  result:=Value;
 end;

 function AxisValue(const aName:string;const aIndex:TPasLLMInt32):TPasLLMInt32;
 var Values:TPasJSONItemArray;
     Value:TPasLLMInt64;
 begin
  Values:=Config.Properties[aName] as TPasJSONItemArray;
  if (not assigned(Values)) or (Values.Count<>3) then begin
   raise EReadError.Create('Expected three Z-Image rotary axes');
  end;
  Value:=TPasJSON.GetInt64(Values.Items[aIndex]);
  if (Value<=0) or (Value>high(TPasLLMInt32)) then begin
   raise EReadError.Create('Invalid Z-Image rotary axis');
  end;
  result:=Value;
 end;

begin

 inherited Create;

 Directory:=IncludeTrailingPathDelimiter(aDirectory);
 Stream:=TFileStream.Create(Directory+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Item:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Item as TPasJSONItemObject;
   if TPasJSON.GetString(Config.Properties['_class_name'])<>'ZImageTransformer2DModel' then begin
    raise EReadError.Create('Expected a ZImageTransformer2DModel component directory');
   end;

   fWidth:=ReadSize('dim',3840);
   Heads:=ReadSize('n_heads',30);
   fChannels:=ReadSize('in_channels',16);
   fCaption:=ReadSize('cap_feat_dim',2560);
   fDepth:=ReadSize('n_layers',30);
   fRefiners:=ReadSize('n_refiner_layers',2);
   fQKNorm:=TPasJSON.GetBoolean(Config.Properties['qk_norm'],true);
   fEpsilon:=TPasJSON.GetNumber(Config.Properties['norm_eps'],1e-5);
   fTheta:=TPasJSON.GetNumber(Config.Properties['rope_theta'],256.0);
   fTimeScale:=TPasJSON.GetNumber(Config.Properties['t_scale'],1000.0);

   for Axis:=0 to 2 do begin
    fAxes[Axis]:=AxisValue('axes_dims',Axis);
    fLimits[Axis]:=AxisValue('axes_lens',Axis);
    if Odd(fAxes[Axis]) or (fAxes[Axis]>fWidth) then begin
     raise EReadError.Create('Invalid Z-Image rotary channel count');
    end;
   end;

   fHeadSize:=fWidth div Heads;
   if ((fWidth mod Heads)<>0) or (((fAxes[0]+fAxes[1])+fAxes[2])<>fHeadSize) or
      (fEpsilon<=0) or (fTheta<=0) or (fTimeScale<=0) then begin
    raise EReadError.Create('Incompatible Z-Image transformer dimensions');
   end;

  finally
   Item.Free;
  end;
 finally
  Stream.Free;
 end;

 Weights:=Directory+'diffusion_pytorch_model.safetensors';
 if not FileExists(Weights) then begin
  Weights:=Weights+'.index.json';
 end;
 fWeights:=TPasLLMSafeTensorsCheckpoint.Create(Weights);

 if assigned(aGPU) then begin
  fOps:=TPasLLMCondLayersGPU.Create(aGPU,aPool);
  fWeights.MapReadOnly;
 end else begin
  fOps:=TPasLLMCondLayers.Create(aPool);
 end;

end;

destructor TPasLLMZImageTransformer.Destroy;
begin
 if assigned(fOps) then begin
  fOps.ReleasePacked(self);
 end;
 FreeAndNil(fOps);
 FreeAndNil(fWeights);
 inherited Destroy;
end;

function TPasLLMZImageTransformer.Weight(const aName:string;const aShape:array of TPasLLMInt32):TPasLLMFloatDynamicArray;
var Tensor:TPasLLMSafeTensorsTensor;
    Axis:TPasLLMInt32;
begin

 Tensor:=fWeights.Find(aName);
 if (not assigned(Tensor)) or (length(Tensor.Shape)<>length(aShape)) then begin
  raise EReadError.Create('Missing or incompatible Z-Image tensor '+aName);
 end;
 for Axis:=0 to length(aShape)-1 do begin
  if Tensor.Shape[Axis]<>aShape[Axis] then begin
   raise EReadError.Create('Unexpected Z-Image tensor shape '+aName);
  end;
 end;

 result:=Tensor.ReadAsFloats;

end;

function TPasLLMZImageTransformer.Linear(const aName:string;const aValues:TPasLLMFloatDynamicArray;const aInputs,aOutputs:TPasLLMInt32;
                                         const aBias:boolean):TPasLLMFloatDynamicArray;
var Bias:TPasLLMFloatDynamicArray;
    Index:TPasLLMSizeInt;
    Source:TPasLLMSafeTensorsTensor;
    Matrix:TPasLLMTensor;
    GPU:TPasLLMCondLayersGPU;
    Input,Weights:TPasLLMCondTensor;
begin

 // Key cached device weights by their stable file address, preserving the checkpoint's precision.
 Source:=fWeights.Find(aName+'.weight');
 if assigned(Source) and (Source.DataType=TPasLLMSafeTensorsDataType.BF16) and assigned(Source.MappedData()) and
    (length(Source.Shape)=2) and (Source.Shape[0]=aOutputs) and (Source.Shape[1]=aInputs) and
    (Source.DataSize=((TPasLLMInt64(aOutputs)*aInputs)*2)) then begin
  Matrix:=TPasLLMTensor.Create(Source.MappedData(),TPasLLMTensorDataType.BF16,[CondCount(aOutputs,aInputs)]);
  try
   fOps.BeginLayer;
   try
    result:=fOps.Read(fOps.ProjectPacked(fOps.Load(aValues,aInputs),Matrix,self));
   finally
    fOps.EndLayer;
   end;
  finally
   Matrix.Free;
  end;
 end else if (fOps is TPasLLMCondLayersGPU) and assigned(Source) and (Source.DataType=TPasLLMSafeTensorsDataType.F32) and
             assigned(Source.MappedData()) and (length(Source.Shape)=2) and (Source.Shape[0]=aOutputs) and (Source.Shape[1]=aInputs) and
             (Source.DataSize=((TPasLLMInt64(aOutputs)*aInputs)*SizeOf(TPasLLMFloat))) then begin
  GPU:=TPasLLMCondLayersGPU(fOps);
  GPU.BeginLayer;
  try
   Input:=GPU.Load(aValues,aInputs);
   Weights:=GPU.LoadWeightView(Source.MappedData(),aOutputs,aInputs,self);
   if Input.Rows=1 then begin
    result:=GPU.Read(GPU.ProjectVector(Input,Weights));
   end else begin
    result:=GPU.Read(GPU.Project(Input,Weights));
   end;
  finally
   GPU.EndLayer;
  end;
 end else begin
  result:=HeartProject(fOps,aValues,Weight(aName+'.weight',[aOutputs,aInputs]),aInputs);
 end;
 if aBias then begin
  Bias:=Weight(aName+'.bias',[aOutputs]);
  for Index:=0 to length(result)-1 do begin
   result[Index]:=result[Index]+Bias[Index mod aOutputs];
  end;
 end;

end;

function TPasLLMZImageTransformer.Norm(const aName:string;const aValues:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32;
                                       const aEpsilon:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Weights:TPasLLMFloatDynamicArray;
    Offset,Column:TPasLLMSizeInt;
    Sum:TPasLLMDouble;
    Scale:TPasLLMFloat;
begin

 Weights:=Weight(aName+'.weight',[aWidth]);
 result:=nil;
 SetLength(result,length(aValues));
 Offset:=0;

 while Offset<length(result) do begin

  Sum:=0.0;
  for Column:=0 to aWidth-1 do begin
   Sum:=Sum+sqr(TPasLLMDouble(aValues[Offset+Column]));
  end;

  Scale:=1.0/sqrt((Sum/aWidth)+aEpsilon);
  for Column:=0 to aWidth-1 do begin
   result[Offset+Column]:=(aValues[Offset+Column]*Scale)*Weights[Column];
  end;

  inc(Offset,aWidth);

 end;

end;

function TPasLLMZImageTransformer.Rotary(const aRows,aPatches,aColumns,aTextRows:TPasLLMInt32;const aImage:boolean):TPasLLMFloatDynamicArray;
var Row,Axis,Pair,Offset:TPasLLMInt32;
    Position:array[0..2] of TPasLLMInt32;
    Angle:TPasLLMFloat;
begin

 result:=nil;
 SetLength(result,CondCount(aRows,fHeadSize));
 Offset:=0;
 for Row:=0 to aRows-1 do begin

  // Padded caption tokens continue along the text axis. Padded image patches use the origin.
  FillChar(Position,SizeOf(Position),0);
  if not aImage then begin
   Position[0]:=Row+1;
  end else if Row<aPatches then begin
   Position[0]:=aTextRows+1;
   Position[1]:=Row div aColumns;
   Position[2]:=Row mod aColumns;
  end;

  for Axis:=0 to 2 do begin
   if Position[Axis]>=fLimits[Axis] then begin
    raise EPasLLMImage.Create('Z-Image position exceeds the rotary table');
   end;
   for Pair:=0 to (fAxes[Axis] div 2)-1 do begin
    Angle:=Position[Axis]/Power(fTheta,(2.0*Pair)/fAxes[Axis]);
    result[Offset]:=cos(Angle);
    result[Offset+1]:=sin(Angle);
    inc(Offset,2);
   end;
  end;

 end;

end;

function SiLU(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 if aValue>=0.0 then begin
  result:=aValue/(1.0+exp(-aValue));
 end else begin
  result:=(aValue*exp(aValue))/(1.0+exp(aValue));
 end;
end;

procedure TPasLLMZImageTransformer.Block(const aName:string;var aValues:TPasLLMFloatDynamicArray;const aRotary,aTime:TPasLLMFloatDynamicArray);
var Modulation,Input,Query,Keys,Values,Output,Gate:TPasLLMFloatDynamicArray;
    Index:TPasLLMSizeInt;
    Rows,Hidden:TPasLLMInt32;
    GPU:TPasLLMCondLayersGPU;

 procedure ScaleInput(const aPart:TPasLLMInt32);
 var Offset:TPasLLMSizeInt;
 begin
  if assigned(Modulation) then begin
   for Offset:=0 to length(Input)-1 do begin
    Input[Offset]:=Input[Offset]*(1.0+Modulation[(aPart*fWidth)+(Offset mod fWidth)]);
   end;
  end;
 end;

 procedure AddResidual(const aPart:TPasLLMInt32);
 var Offset:TPasLLMSizeInt;
     Gain:TPasLLMFloat;
 begin
  for Offset:=0 to length(aValues)-1 do begin
   Gain:=1.0;
   if assigned(Modulation) then begin
    Gain:=Modulation[(aPart*fWidth)+(Offset mod fWidth)];
   end;
   aValues[Offset]:=aValues[Offset]+(Gain*Output[Offset]);
  end;
 end;

begin

 Rows:=length(aValues) div fWidth;
 if assigned(aTime) then begin
  Modulation:=Linear(aName+'.adaLN_modulation.0',aTime,length(aTime),4*fWidth,true);
  for Index:=0 to fWidth-1 do begin
   Modulation[fWidth+Index]:=tanh(Modulation[fWidth+Index]);
   Modulation[(3*fWidth)+Index]:=tanh(Modulation[(3*fWidth)+Index]);
  end;
 end;

 // Normalized and rotated queries and keys attend over the complete sequence.
 Input:=Norm(aName+'.attention_norm1',aValues,fWidth,fEpsilon);
 ScaleInput(0);
 Query:=Linear(aName+'.attention.to_q',Input,fWidth,fWidth,false);
 Keys:=Linear(aName+'.attention.to_k',Input,fWidth,fWidth,false);
 Values:=Linear(aName+'.attention.to_v',Input,fWidth,fWidth,false);
 if fQKNorm then begin
  Query:=Norm(aName+'.attention.norm_q',Query,fHeadSize,1e-5);
  Keys:=Norm(aName+'.attention.norm_k',Keys,fHeadSize,1e-5);
 end;
 HeartRotate(Query,aRotary,fWidth,fHeadSize,0);
 HeartRotate(Keys,aRotary,fWidth,fHeadSize,0);

 if (fOps is TPasLLMCondLayersGPU) and ((fHeadSize=128) or (fHeadSize=64)) then begin
  GPU:=TPasLLMCondLayersGPU(fOps);
  GPU.BeginLayer;
  try
   Output:=GPU.Read(GPU.FullAttention(GPU.Load(Query,fWidth),GPU.Load(Keys,fWidth),GPU.Load(Values,fWidth),fHeadSize));
  finally
   GPU.EndLayer;
  end;
 end else begin
  Output:=HeartAttention(Query,Keys,Values,fWidth,fWidth,fHeadSize,Rows,0,false);
 end;
 Output:=Linear(aName+'.attention.to_out.0',Output,fWidth,fWidth,false);
 Output:=Norm(aName+'.attention_norm2',Output,fWidth,fEpsilon);
 AddResidual(1);

 // The feed-forward branch has an independent scale and residual gate.
 Input:=Norm(aName+'.ffn_norm1',aValues,fWidth,fEpsilon);
 ScaleInput(2);
 Hidden:=(8*fWidth) div 3;
 Gate:=Linear(aName+'.feed_forward.w1',Input,fWidth,Hidden,false);
 Output:=Linear(aName+'.feed_forward.w3',Input,fWidth,Hidden,false);
 for Index:=0 to length(Output)-1 do begin
  Output[Index]:=SiLU(Gate[Index])*Output[Index];
 end;
 Output:=Linear(aName+'.feed_forward.w2',Output,Hidden,fWidth,false);
 Output:=Norm(aName+'.ffn_norm2',Output,fWidth,fEpsilon);
 AddResidual(3);

end;

function TPasLLMZImageTransformer.Predict(const aLatents,aText:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;
                                          const aTime:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Image,Text,Time,ImageRotary,TextRotary,JointRotary,Joint,Scale,Patches:TPasLLMFloatDynamicArray;
    LatentCount,Index,Offset:TPasLLMSizeInt;
    Count,Rows,TextRows,PaddedText,PaddedImage,TimeWidth,PatchWidth,Row,Channel,Layer:TPasLLMInt32;
    Mean,Variance:TPasLLMDouble;
    Angle,Factor:TPasLLMFloat;

 procedure TransferPatches(const aPack:boolean;var aPixels,aPatchValues:TPasLLMFloatDynamicArray);
 var Y,X,DY,DX:TPasLLMInt32;
     Source,Target:TPasLLMSizeInt;
 begin
  Target:=0;
  for Y:=0 to (aHeight div 2)-1 do begin
   for X:=0 to (aWidth div 2)-1 do begin
    for DY:=0 to 1 do begin
     for DX:=0 to 1 do begin
      Source:=((((TPasLLMSizeInt(Y)*2)+DY)*aWidth)+((X*2)+DX))*fChannels;
      if aPack then begin
       Move(aPixels[Source],aPatchValues[Target],fChannels*SizeOf(TPasLLMFloat));
      end else begin
       Move(aPatchValues[Target],aPixels[Source],fChannels*SizeOf(TPasLLMFloat));
      end;
      inc(Target,fChannels);
     end;
    end;
   end;
  end;
 end;

 procedure Pad(var aData:TPasLLMFloatDynamicArray;const aRows,aPadded:TPasLLMInt32;const aName:string);
 var Learned:TPasLLMFloatDynamicArray;
     Token:TPasLLMInt32;
 begin
  if aPadded>aRows then begin
   Learned:=Weight(aName,[1,fWidth]);
   SetLength(aData,CondCount(aPadded,fWidth));
   for Token:=aRows to aPadded-1 do begin
    Move(Learned[0],aData[TPasLLMSizeInt(Token)*fWidth],fWidth*SizeOf(TPasLLMFloat));
   end;
  end;
 end;

begin

 LatentCount:=PasLLMImageValueCount(aWidth,aHeight,fChannels,SizeOf(TPasLLMFloat));
 if Odd(aWidth) or Odd(aHeight) or (length(aLatents)<>LatentCount) or (length(aText)=0) or
    ((length(aText) mod fCaption)<>0) or IsNan(aTime) or IsInfinite(aTime) then begin
  raise EPasLLMImage.Create('Invalid Z-Image latent, caption or model time');
 end;
 PatchWidth:=4*fChannels;
 if TPasLLMInt64(LatentCount div PatchWidth)+(length(aText) div fCaption)+64>high(TPasLLMInt32) then begin
  raise EPasLLMImage.Create('Z-Image sequence exceeds backend index range');
 end;
 Count:=LatentCount div PatchWidth;
 TextRows:=length(aText) div fCaption;
 PaddedText:=((TextRows+31) div 32)*32;
 PaddedImage:=((Count+31) div 32)*32;
 Rows:=PaddedText+PaddedImage;
 if (TPasLLMInt64(Rows)*((8*fWidth) div 3))>high(TPasLLMInt32) then begin
  raise EPasLLMImage.Create('Z-Image activation exceeds backend index range');
 end;

 // Embed the timestep in the model's cosine-then-sine order.
 TimeWidth:=Min(256,fWidth);
 SetLength(Time,256);
 for Index:=0 to 127 do begin
  Angle:=exp((-ln(10000.0)*Index)/128.0);
  Angle:=(aTime*fTimeScale)*Angle;
  Time[Index]:=cos(Angle);
  Time[128+Index]:=sin(Angle);
 end;
 Time:=Linear('t_embedder.mlp.0',Time,256,1024,true);
 for Index:=0 to length(Time)-1 do begin
  Time[Index]:=SiLU(Time[Index]);
 end;
 Time:=Linear('t_embedder.mlp.2',Time,1024,TimeWidth,true);

 // Refine image patches and caption tokens in their own position spaces.
 SetLength(Patches,LatentCount);
 Image:=aLatents;
 TransferPatches(true,Image,Patches);
 Image:=Linear('all_x_embedder.2-1',Patches,PatchWidth,fWidth,true);
 Pad(Image,Count,PaddedImage,'x_pad_token');
 ImageRotary:=Rotary(PaddedImage,Count,aWidth div 2,PaddedText,true);

 Text:=Norm('cap_embedder.0',aText,fCaption,fEpsilon);
 Text:=Linear('cap_embedder.1',Text,fCaption,fWidth,true);
 Pad(Text,TextRows,PaddedText,'cap_pad_token');
 TextRotary:=Rotary(PaddedText,0,0,PaddedText,false);

 for Layer:=0 to fRefiners-1 do begin
  Block('noise_refiner.'+IntToStr(Layer),Image,ImageRotary,Time);
  Block('context_refiner.'+IntToStr(Layer),Text,TextRotary,nil);
 end;

 // The joint stream begins with image positions and ends with the padded caption.
 Joint:=Concat(Image,Text);
 JointRotary:=Concat(ImageRotary,TextRotary);
 for Layer:=0 to fDepth-1 do begin
  Block('layers.'+IntToStr(Layer),Joint,JointRotary,Time);
 end;

 for Index:=0 to length(Time)-1 do begin
  Time[Index]:=SiLU(Time[Index]);
 end;
 Scale:=Linear('all_final_layer.2-1.adaLN_modulation.1',Time,TimeWidth,fWidth,true);

 // Only actual image patches contribute to the decoded output.
 SetLength(Joint,CondCount(Count,fWidth));
 for Row:=0 to Count-1 do begin

  Offset:=TPasLLMSizeInt(Row)*fWidth;
  Mean:=0.0;
  for Channel:=0 to fWidth-1 do begin
   Mean:=Mean+Joint[Offset+Channel];
  end;
  Mean:=Mean/fWidth;

  Variance:=0.0;
  for Channel:=0 to fWidth-1 do begin
   Variance:=Variance+sqr(Joint[Offset+Channel]-Mean);
  end;
  Factor:=1.0/sqrt((Variance/fWidth)+1e-6);
  for Channel:=0 to fWidth-1 do begin
   Joint[Offset+Channel]:=((Joint[Offset+Channel]-Mean)*Factor)*(1.0+Scale[Channel]);
  end;

 end;

 Patches:=Linear('all_final_layer.2-1.linear',Joint,fWidth,PatchWidth,true);
 result:=nil;
 SetLength(result,LatentCount);
 TransferPatches(false,result,Patches);

end;

end.
