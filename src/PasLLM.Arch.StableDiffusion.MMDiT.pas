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
unit PasLLM.Arch.StableDiffusion.MMDiT;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.StableDiffusion.Layers;

type TPasLLMStableDiffusion35ControlNet=class;
     TPasLLMStableDiffusionControlResiduals=array of TPasLLMFloatDynamicArray;

     { TPasLLMStableDiffusionMMDiT }
     TPasLLMStableDiffusionMMDiT=class(TPasLLMStableDiffusionLayers)
      private
       // Names the feature map of the base class here, as Delphi does not resolve nested types of an ancestor
       type TFeatureMap=TPasLLMStableDiffusionLayers.TFeatureMap;
      private
       fWidth:TPasLLMInt32;
       fDepth:TPasLLMInt32;
       fHeads:TPasLLMInt32;
       fHeadWidth:TPasLLMInt32;
       fPatch:TPasLLMInt32;
       fInChannels:TPasLLMInt32;
       fOutChannels:TPasLLMInt32;
       fMaximumGrid:TPasLLMInt32;
       fTextWidth:TPasLLMInt32;
       fPooledWidth:TPasLLMInt32;
       fDual:TPasLLMInt32DynamicArray;
       fQKNorm:boolean;
       function Patch(const aSample:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;const aControl:boolean=false):TFeatureMap;
       function Unpatch(const aTokens:TFeatureMap;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Condition(const aTime:TPasLLMFloat;const aPooled:TPasLLMFloatDynamicArray):TFeatureMap;
       procedure HeadNorm(var aInput:TFeatureMap;const aName:string);
       function Modulate(const aInput,aParams:TFeatureMap;const aShift,aScale:TPasLLMInt32):TFeatureMap;
       function FinalModulation(const aInput,aParams:TFeatureMap):TFeatureMap;
       procedure AddGated(var aTarget:TFeatureMap;const aBranch,aParams:TFeatureMap;const aGate:TPasLLMInt32);
       procedure Attention(const aImage,aText:TFeatureMap;const aName:string;const aFinal:boolean;out aImageOut,aTextOut:TFeatureMap);
       function FeedForward(const aInput:TFeatureMap;const aName:string):TFeatureMap;
       procedure Block(var aImage,aText:TFeatureMap;const aTime:TFeatureMap;const aLayer:TPasLLMInt32);
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil;const aOriginalFile:string='');
       destructor Destroy; override;
       // HWC latents and token-major joint CLIP/T5 states, plus the concatenated CLIP pooled projections.
       function Predict(const aSample:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;const aTime:TPasLLMFloat;
                        const aText,aPooled:TPasLLMFloatDynamicArray;const aControl:TPasLLMStableDiffusion35ControlNet=nil;
                        const aControlLatents:TPasLLMFloatDynamicArray=nil;const aControlScale:TPasLLMFloat=1.0):TPasLLMFloatDynamicArray;
       property LatentChannels:TPasLLMInt32 read fInChannels;
       property OutputChannels:TPasLLMInt32 read fOutChannels;
       property TextWidth:TPasLLMInt32 read fTextWidth;
       property PooledWidth:TPasLLMInt32 read fPooledWidth;
       property PatchSize:TPasLLMInt32 read fPatch;
     end;

     // Stability's SD3.5 Large Canny, Depth and Blur models all share the base's noisy image patch embedding.
     TPasLLMStableDiffusion35ControlNet=class(TPasLLMStableDiffusionMMDiT)
      private
       // Names the feature map of the base class here, as Delphi does not resolve nested types of an ancestor
       type TFeatureMap=TPasLLMStableDiffusionLayers.TFeatureMap;
      private
       function Residuals(const aBase:TFeatureMap;const aCondition,aPooled:TPasLLMFloatDynamicArray;
                          const aWidth,aHeight:TPasLLMInt32;const aTime:TPasLLMFloat):TPasLLMStableDiffusionControlResiduals;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.SafeTensors,PasLLM.Arch.Gemma4.Layers,PasLLM.Arch.StableDiffusion.Original;

constructor TPasLLMStableDiffusionMMDiT.Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU;const aOriginalFile:string);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Dual:TPasJSONItemArray;
    Norm:string;
    Index:TPasLLMInt32;
    Layer:TPasLLMInt64;

 function Count(const aKey:string):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin
  Value:=TPasJSON.GetInt64(Config.Properties[aKey],-1);
  if (Value<=0) or (Value>(high(TPasLLMInt32) div 9)) then begin
   raise EConvertError.Create('Invalid SD3 transformer '+aKey);
  end;
  result:=Value;
 end;

begin

 inherited Create;

 if (self is TPasLLMStableDiffusion35ControlNet) and FileExists(aDirectory) then begin

  // Stability's three standalone Large ControlNets share this published architecture.
  fDepth:=19;
  fHeads:=38;
  fHeadWidth:=64;
  fWidth:=fHeads*fHeadWidth;
  fPooledWidth:=2048;
  fPatch:=2;
  fInChannels:=16;
  fOutChannels:=16;

  fWeights:=TPasLLMSafeTensorsCheckpoint.Create(aDirectory);
  if assigned(fWeights.Find('transformer_blocks.0.attn.qkv.weight')) then begin
   fOriginal:=TPasLLMStableDiffusionOriginal.Create(fWeights,'controlnet',fDepth);
  end else if not assigned(fWeights.Find('transformer_blocks.0.attn.to_q.weight')) then begin
   raise EConvertError.Create('Expected a standalone SD3.5 Large ControlNet');
  end;
  if (not assigned(FindWeight('controlnet_blocks.18.weight'))) or assigned(FindWeight('controlnet_blocks.19.weight')) then begin
   raise EConvertError.Create('Expected 19 SD3.5 Large control blocks');
  end;

  CreateLayers(aPool,aBackend);
  exit;

 end;

 Stream:=TFileStream.Create(IncludeTrailingPathDelimiter(aDirectory)+'config.json',fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   fDepth:=Count('num_layers');
   fHeads:=Count('num_attention_heads');
   fHeadWidth:=Count('attention_head_dim');
   fWidth:=ElementCount(fHeads,fHeadWidth,1);
   fPooledWidth:=Count('pooled_projection_dim');
   fPatch:=Count('patch_size');
   fInChannels:=Count('in_channels');
   fOutChannels:=Count('out_channels');
   Norm:=TPasJSON.GetString(Config.Properties['qk_norm']);
   fQKNorm:=Norm='rms_norm';
   if (Norm<>'') and (not fQKNorm) then begin
    raise EConvertError.Create('Unsupported SD3 attention configuration');
   end;

   if self is TPasLLMStableDiffusion35ControlNet then begin
    if (TPasJSON.GetString(Config.Properties['_class_name'])<>'SD3ControlNetModel') or
       (not (Config.Properties['joint_attention_dim'] is TPasJSONItemNull)) or fQKNorm or
       TPasJSON.GetBoolean(Config.Properties['use_pos_embed'],true) or
       TPasJSON.GetBoolean(Config.Properties['force_zeros_for_pooled_projection'],true) or
       (TPasJSON.GetInt64(Config.Properties['extra_conditioning_channels'],0)<>0) then begin
     raise EConvertError.Create('Expected an SD3.5 Large image-only ControlNet');
    end;
   end else begin
    if (TPasJSON.GetString(Config.Properties['_class_name'])<>'SD3Transformer2DModel') or
       (Count('caption_projection_dim')<>fWidth) then begin
     raise EConvertError.Create('Expected an SD3 diffusion transformer');
    end;
    fTextWidth:=Count('joint_attention_dim');
    fMaximumGrid:=Count('pos_embed_max_size');
   end;

   // SD3.5 Medium adds image-only attention in the specifically listed joint blocks.
   SetLength(fDual,fDepth);
   Dual:=Config.Properties['dual_attention_layers'] as TPasJSONItemArray;
   if assigned(Dual) then begin
    for Index:=0 to Dual.Count-1 do begin
     Layer:=TPasJSON.GetInt64(Dual.Items[Index],-1);
     if (Layer<0) or (Layer>=fDepth) then begin
      raise EConvertError.Create('Invalid SD3 dual attention layer');
     end;
     fDual[Layer]:=1;
    end;
   end;

  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;

 if aOriginalFile<>'' then begin
  OpenOriginal(aOriginalFile,'transformer');
 end else begin
  OpenWeights(aDirectory);
 end;
 CreateLayers(aPool,aBackend);

end;

destructor TPasLLMStableDiffusionMMDiT.Destroy;
begin

 fDual:=nil;

 inherited Destroy;

end;

function TPasLLMStableDiffusionMMDiT.Patch(const aSample:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;const aControl:boolean):TFeatureMap;
var Positions:TPasLLMSafeTensorsTensor;
    RowPosition,Bias,Windows,Weights:TPasLLMFloatDynamicArray;
    X,Y,PixelX,PixelY,Channel,Index,First,Depth,Left,Top:TPasLLMInt32;
    Name:string;
begin

 if aControl then begin
  Name:='pos_embed_input.proj';
 end else begin
  Name:='pos_embed.proj';
 end;
 result.Width:=aWidth div fPatch;
 result.Height:=aHeight div fPatch;
 result.Channels:=fWidth;
 Depth:=ElementCount(fInChannels,fPatch,fPatch);
 SetLength(Windows,ElementCount(result.Width,result.Height,Depth));

 Index:=0;
 for Y:=0 to result.Height-1 do begin
  for X:=0 to result.Width-1 do begin
   for Channel:=0 to fInChannels-1 do begin
    for PixelY:=Y*fPatch to ((Y+1)*fPatch)-1 do begin
     for PixelX:=X*fPatch to ((X+1)*fPatch)-1 do begin
      Windows[Index]:=aSample[(((PixelY*aWidth)+PixelX)*fInChannels)+Channel];
      inc(Index);
     end;
    end;
   end;
  end;
 end;

 Weights:=Parameter(Name+'.weight',[fWidth,fInChannels,fPatch,fPatch]);
 Bias:=Parameter(Name+'.bias',[fWidth]);
 result.Values:=Product(Windows,Weights,Depth);

 if aControl then begin
  for Index:=0 to high(result.Values) do begin
   result.Values[Index]:=result.Values[Index]+Bias[Index mod fWidth];
  end;
  exit;
 end;

 // A full Large positional table occupies hundreds of MiB. Read only the centered patch rows we use.
 Positions:=FindWeight('pos_embed.pos_embed');
 if (not assigned(Positions)) or (length(Positions.Shape)<>3) or (Positions.Shape[0]<>1) or
    (Positions.Shape[1]<>(TPasLLMInt64(fMaximumGrid)*fMaximumGrid)) or (Positions.Shape[2]<>fWidth) then begin
  raise EConvertError.Create('Invalid SD3 position embedding table');
 end;

 Left:=(fMaximumGrid-result.Width) div 2;
 Top:=(fMaximumGrid-result.Height) div 2;
 for Y:=0 to result.Height-1 do begin
  RowPosition:=Positions.ReadAsFloats((((TPasLLMInt64(Top+Y)*fMaximumGrid)+Left)*fWidth),result.Width*fWidth);
  First:=Y*result.Width*fWidth;
  for Index:=0 to high(RowPosition) do begin
   result.Values[First+Index]:=(result.Values[First+Index]+Bias[Index mod fWidth])+RowPosition[Index];
  end;
 end;

end;

function TPasLLMStableDiffusionMMDiT.Unpatch(const aTokens:TFeatureMap;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var X,Y,PixelX,PixelY,Index,Offset:TPasLLMInt32;
begin

 result:=nil;
 SetLength(result,ElementCount(aWidth,aHeight,fOutChannels));
 Index:=0;

 for Y:=0 to aTokens.Height-1 do begin
  for X:=0 to aTokens.Width-1 do begin
   for PixelY:=Y*fPatch to ((Y+1)*fPatch)-1 do begin
    for PixelX:=X*fPatch to ((X+1)*fPatch)-1 do begin
     Offset:=((PixelY*aWidth)+PixelX)*fOutChannels;
     Move(aTokens.Values[Index],result[Offset],fOutChannels*SizeOf(TPasLLMFloat));
     inc(Index,fOutChannels);
    end;
   end;
  end;
 end;

end;

function TPasLLMStableDiffusionMMDiT.Condition(const aTime:TPasLLMFloat;const aPooled:TPasLLMFloatDynamicArray):TFeatureMap;
var Time,Text:TFeatureMap;
    Index:TPasLLMInt32;
    Angle:TPasLLMFloat;
begin

 Time.Width:=1;
 Time.Height:=1;
 Time.Channels:=256;
 SetLength(Time.Values,Time.Channels);
 for Index:=0 to 127 do begin
  Angle:=aTime*exp((-ln(10000.0)*Index)/128.0);
  Time.Values[Index]:=cos(Angle);
  Time.Values[128+Index]:=sin(Angle);
 end;

 Time:=Convolve(Time,'time_text_embed.timestep_embedder.linear_1',fWidth,1);
 ApplySiLU(Time.Values);
 Time:=Convolve(Time,'time_text_embed.timestep_embedder.linear_2',fWidth,1);

 Text.Width:=1;
 Text.Height:=1;
 Text.Channels:=fPooledWidth;
 Text.Values:=aPooled;
 Text:=Convolve(Text,'time_text_embed.text_embedder.linear_1',fWidth,1);
 ApplySiLU(Text.Values);
 Text:=Convolve(Text,'time_text_embed.text_embedder.linear_2',fWidth,1);

 // All AdaLN modules project SiLU of the same joint conditioning.
 result:=Time;
 for Index:=0 to fWidth-1 do begin
  result.Values[Index]:=result.Values[Index]+Text.Values[Index];
 end;
 ApplySiLU(result.Values);

end;

procedure TPasLLMStableDiffusionMMDiT.HeadNorm(var aInput:TFeatureMap;const aName:string);
var Weight:TPasLLMFloatDynamicArray;
    Offset,Channel:TPasLLMInt32;
    Squares,Inverse:TPasLLMDouble;
begin

 if not fQKNorm then begin
  exit;
 end;
 Weight:=Parameter(aName+'.weight',[fHeadWidth]);

 Offset:=0;
 while Offset<length(aInput.Values) do begin
  Squares:=0.0;
  for Channel:=0 to fHeadWidth-1 do begin
   Squares:=Squares+sqr(TPasLLMDouble(aInput.Values[Offset+Channel]));
  end;

  Inverse:=1.0/sqrt((Squares/fHeadWidth)+1.0e-6);
  for Channel:=0 to fHeadWidth-1 do begin
   aInput.Values[Offset+Channel]:=(aInput.Values[Offset+Channel]*Inverse)*Weight[Channel];
  end;
  inc(Offset,fHeadWidth);
 end;

end;

function TPasLLMStableDiffusionMMDiT.Modulate(const aInput,aParams:TFeatureMap;const aShift,aScale:TPasLLMInt32):TFeatureMap;
var Row,Column,Offset,Shift,Scale:TPasLLMInt32;
    Mean,Variance,Delta,Inverse:TPasLLMDouble;
begin

 result.Width:=aInput.Width;
 result.Height:=aInput.Height;
 result.Channels:=fWidth;
 SetLength(result.Values,length(aInput.Values));
 Shift:=aShift*fWidth;
 Scale:=aScale*fWidth;

 for Row:=0 to (aInput.Width*aInput.Height)-1 do begin
  Offset:=Row*fWidth;
  Mean:=0.0;
  for Column:=0 to fWidth-1 do begin
   Mean:=Mean+aInput.Values[Offset+Column];
  end;
  Mean:=Mean/fWidth;

  Variance:=0.0;
  for Column:=0 to fWidth-1 do begin
   Delta:=aInput.Values[Offset+Column]-Mean;
   Variance:=Variance+sqr(Delta);
  end;

  Inverse:=1.0/sqrt((Variance/fWidth)+1.0e-6);
  for Column:=0 to fWidth-1 do begin
   result.Values[Offset+Column]:=(((aInput.Values[Offset+Column]-Mean)*Inverse)*(1.0+aParams.Values[Scale+Column]))+
                                 aParams.Values[Shift+Column];
  end;
 end;

end;

function TPasLLMStableDiffusionMMDiT.FinalModulation(const aInput,aParams:TFeatureMap):TFeatureMap;
begin

 // Stability stores shift then scale. Diffusers swaps the halves of the two final AdaLN projections.
 if assigned(fOriginal) then begin
  result:=Modulate(aInput,aParams,0,1);
 end else begin
  result:=Modulate(aInput,aParams,1,0);
 end;

end;

procedure TPasLLMStableDiffusionMMDiT.AddGated(var aTarget:TFeatureMap;const aBranch,aParams:TFeatureMap;const aGate:TPasLLMInt32);
var Index,Column,Offset:TPasLLMInt32;
begin

 Offset:=aGate*fWidth;
 Column:=0;
 for Index:=0 to high(aTarget.Values) do begin
  aTarget.Values[Index]:=aTarget.Values[Index]+(aBranch.Values[Index]*aParams.Values[Offset+Column]);
  inc(Column);
  if Column=fWidth then begin
   Column:=0;
  end;
 end;

end;

procedure TPasLLMStableDiffusionMMDiT.Attention(const aImage,aText:TFeatureMap;const aName:string;
                                               const aFinal:boolean;out aImageOut,aTextOut:TFeatureMap);
var Query,Key,Value,Other,Attended,Split:TFeatureMap;
    ImageElements:TPasLLMInt32;

 procedure Append(var aFirst:TFeatureMap;const aSecond:TFeatureMap);
 var Original:TPasLLMInt32;
 begin

  Original:=length(aFirst.Values);
  aFirst.Width:=(aFirst.Width*aFirst.Height)+(aSecond.Width*aSecond.Height);
  aFirst.Height:=1;
  SetLength(aFirst.Values,ElementCount(aFirst.Width,1,fWidth));
  Move(aSecond.Values[0],aFirst.Values[Original],length(aSecond.Values)*SizeOf(TPasLLMFloat));

 end;

begin

 Query:=Convolve(aImage,aName+'.to_q',fWidth,1);
 Key:=Convolve(aImage,aName+'.to_k',fWidth,1);
 Value:=Convolve(aImage,aName+'.to_v',fWidth,1);
 HeadNorm(Query,aName+'.norm_q');
 HeadNorm(Key,aName+'.norm_k');

 if length(aText.Values)>0 then begin

  // Joint attention uses image tokens first and independently projected text tokens second.
  Other:=Convolve(aText,aName+'.add_q_proj',fWidth,1);
  HeadNorm(Other,aName+'.norm_added_q');
  Append(Query,Other);

  Other:=Convolve(aText,aName+'.add_k_proj',fWidth,1);
  HeadNorm(Other,aName+'.norm_added_k');
  Append(Key,Other);

  Other:=Convolve(aText,aName+'.add_v_proj',fWidth,1);
  Append(Value,Other);

 end;

 Attended:=AttentionRows(Query,Key,Value,fHeads);
 ImageElements:=length(aImage.Values);
 Split.Width:=aImage.Width;
 Split.Height:=aImage.Height;
 Split.Channels:=fWidth;
 Split.Values:=copy(Attended.Values,0,ImageElements);
 aImageOut:=Convolve(Split,aName+'.to_out.0',fWidth,1);

 aTextOut:=Default(TFeatureMap);
 if (length(aText.Values)>0) and (not aFinal) then begin
  Split.Width:=aText.Width;
  Split.Height:=aText.Height;
  Split.Values:=copy(Attended.Values,ImageElements,length(aText.Values));
  aTextOut:=Convolve(Split,aName+'.to_add_out',fWidth,1);
 end;

end;

function TPasLLMStableDiffusionMMDiT.FeedForward(const aInput:TFeatureMap;const aName:string):TFeatureMap;
var Hidden:TFeatureMap;
    Index:TPasLLMInt32;
begin

 Hidden:=Convolve(aInput,aName+'.net.0.proj',fWidth*4,1);
 for Index:=0 to high(Hidden.Values) do begin
  Hidden.Values[Index]:=GemmaGELU(Hidden.Values[Index]);
 end;

 result:=Convolve(Hidden,aName+'.net.2',fWidth,1);

end;

procedure TPasLLMStableDiffusionMMDiT.Block(var aImage,aText:TFeatureMap;const aTime:TFeatureMap;const aLayer:TPasLLMInt32);
var Prefix:string;
    Final,Dual:boolean;
    ImageParams,TextParams,Normalized,NormalizedText,Second,ImageBranch,TextBranch,Empty:TFeatureMap;
begin

 Prefix:='transformer_blocks.'+IntToStr(aLayer);
 Final:=aLayer=fDepth-1;
 Dual:=fDual[aLayer]<>0;

 ImageParams:=Convolve(aTime,Prefix+'.norm1.linear',(6+(3*ord(Dual)))*fWidth,1);
 Normalized:=Modulate(aImage,ImageParams,0,1);

 if Final then begin
  TextParams:=Convolve(aTime,Prefix+'.norm1_context.linear',2*fWidth,1);
  NormalizedText:=FinalModulation(aText,TextParams);
 end else begin
  TextParams:=Convolve(aTime,Prefix+'.norm1_context.linear',6*fWidth,1);
  NormalizedText:=Modulate(aText,TextParams,0,1);
 end;

 Second:=Default(TFeatureMap);
 if Dual then begin
  Second:=Modulate(aImage,ImageParams,6,7);
 end;
 Attention(Normalized,NormalizedText,Prefix+'.attn',Final,ImageBranch,TextBranch);
 AddGated(aImage,ImageBranch,ImageParams,2);

 if Dual then begin
  Empty:=Default(TFeatureMap);
  Attention(Second,Empty,Prefix+'.attn2',true,ImageBranch,Normalized);
  AddGated(aImage,ImageBranch,ImageParams,8);
 end;

 Normalized:=Modulate(aImage,ImageParams,3,4);
 ImageBranch:=FeedForward(Normalized,Prefix+'.ff');
 AddGated(aImage,ImageBranch,ImageParams,5);

 if not Final then begin
  AddGated(aText,TextBranch,TextParams,2);
  NormalizedText:=Modulate(aText,TextParams,3,4);
  TextBranch:=FeedForward(NormalizedText,Prefix+'.ff_context');
  AddGated(aText,TextBranch,TextParams,5);
 end;

end;

function TPasLLMStableDiffusion35ControlNet.Residuals(const aBase:TFeatureMap;const aCondition,aPooled:TPasLLMFloatDynamicArray;
                                                     const aWidth,aHeight:TPasLLMInt32;const aTime:TPasLLMFloat):TPasLLMStableDiffusionControlResiduals;
var Hidden,Time,Params,Normalized,Branch,Empty,Unused:TFeatureMap;
    Layer,Index:TPasLLMInt32;
    Prefix:string;
begin

 result:=nil;
 if (length(aCondition)<>ElementCount(aWidth,aHeight,fInChannels)) or (length(aPooled)<>fPooledWidth) or
    (aBase.Width*fPatch<>aWidth) or (aBase.Height*fPatch<>aHeight) or (aBase.Channels<>fWidth) then begin
  raise EArgumentException.Create('SD3.5 ControlNet and base dimensions disagree');
 end;

 Hidden:=Patch(aCondition,aWidth,aHeight,true);
 for Index:=0 to high(Hidden.Values) do begin
  Hidden.Values[Index]:=Hidden.Values[Index]+aBase.Values[Index];
 end;

 Time:=Condition(aTime,aPooled);
 Empty:=Default(TFeatureMap);
 SetLength(result,fDepth);

 for Layer:=0 to fDepth-1 do begin
  Prefix:='transformer_blocks.'+IntToStr(Layer);
  Params:=Convolve(Time,Prefix+'.norm1.linear',6*fWidth,1);
  Normalized:=Modulate(Hidden,Params,0,1);
  Attention(Normalized,Empty,Prefix+'.attn',true,Branch,Unused);
  AddGated(Hidden,Branch,Params,2);

  Normalized:=Modulate(Hidden,Params,3,4);
  Branch:=FeedForward(Normalized,Prefix+'.ff');
  AddGated(Hidden,Branch,Params,5);

  Branch:=Convolve(Hidden,'controlnet_blocks.'+IntToStr(Layer),fWidth,1);
  result[Layer]:=Branch.Values;
 end;

end;

function TPasLLMStableDiffusionMMDiT.Predict(const aSample:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;
                                            const aTime:TPasLLMFloat;const aText,aPooled:TPasLLMFloatDynamicArray;
                                            const aControl:TPasLLMStableDiffusion35ControlNet;const aControlLatents:TPasLLMFloatDynamicArray;
                                            const aControlScale:TPasLLMFloat):TPasLLMFloatDynamicArray;
var Hidden,Text,Time,Params:TFeatureMap;
    Residuals:TPasLLMStableDiffusionControlResiduals;
    Layer,Index,ControlBlock:TPasLLMInt32;
begin

 if self is TPasLLMStableDiffusion35ControlNet then begin
  raise EArgumentException.Create('SD3.5 ControlNet requires a base denoiser');
 end;
 if (length(aSample)<>ElementCount(aWidth,aHeight,fInChannels)) or ((aWidth mod fPatch)<>0) or ((aHeight mod fPatch)<>0) or
    ((aWidth div fPatch)>fMaximumGrid) or ((aHeight div fPatch)>fMaximumGrid) or (length(aText)=0) or
    ((length(aText) mod fTextWidth)<>0) or (length(aPooled)<>fPooledWidth) then begin
  raise EArgumentException.Create('Invalid SD3 latents, joint text or pooled projections');
 end;

 Hidden:=Patch(aSample,aWidth,aHeight);
 Residuals:=nil;
 if assigned(aControl) and (aControlScale<>0.0) then begin
  Residuals:=aControl.Residuals(Hidden,aControlLatents,aPooled,aWidth,aHeight,aTime);
 end;

 Text.Values:=aText;
 Text.Width:=length(aText) div fTextWidth;
 Text.Height:=1;
 Text.Channels:=fTextWidth;
 Text:=Convolve(Text,'context_embedder',fWidth,1);
 Time:=Condition(aTime,aPooled);

 for Layer:=0 to fDepth-1 do begin
  Block(Hidden,Text,Time,Layer);
  if (length(Residuals)>0) and (Layer<fDepth-1) then begin
   ControlBlock:=(TPasLLMInt64(Layer)*length(Residuals)) div fDepth;
   for Index:=0 to high(Hidden.Values) do begin
    Hidden.Values[Index]:=Hidden.Values[Index]+(Residuals[ControlBlock][Index]*aControlScale);
   end;
  end;
 end;

 Params:=Convolve(Time,'norm_out.linear',2*fWidth,1);
 Hidden:=FinalModulation(Hidden,Params);
 Hidden:=Convolve(Hidden,'proj_out',ElementCount(fPatch,fPatch,fOutChannels),1);
 result:=Unpatch(Hidden,aWidth,aHeight);

end;

end.
