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
unit PasLLM.Arch.StableDiffusion.UNet;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Backend.GPU,PasLLM.Arch.StableDiffusion.Layers;

type { TPasLLMStableDiffusionUNet }
     TPasLLMStableDiffusionUNet=class(TPasLLMStableDiffusionLayers)
      private
       // Names the feature map of the base class here, as Delphi does not resolve nested types of an ancestor
       type TFeatureMap=TPasLLMStableDiffusionLayers.TFeatureMap;
       type TStage=record
             Channels:TPasLLMInt32;
             Heads:TPasLLMInt32;
             Depth:TPasLLMInt32;
             DownAttention:boolean;
             UpAttention:boolean;
             OnlyCross:boolean;
            end;
            TStages=array of TStage;
            TFeatureMaps=array of TFeatureMap;
       var fStages:TStages;
           fLayersPerBlock:TPasLLMInt32;
           fTextWidth:TPasLLMInt32;
           fTimeWidth:TPasLLMInt32;
           fAddedTimeWidth:TPasLLMInt32;
           fAddedInputWidth:TPasLLMInt32;
           fInChannels:TPasLLMInt32;
           fOutChannels:TPasLLMInt32;
           fNormEpsilon:TPasLLMFloat;
           fXL:boolean;
           fClassCount:TPasLLMInt32;
       procedure LoadConfig(const aFileName:string);
       class function Vector(const aValues:TPasLLMFloatDynamicArray):TFeatureMap; static;
       class procedure AddTo(var aTarget:TFeatureMap;const aResidual:TFeatureMap); static;
       class function Concatenate(const aFirst,aSecond:TFeatureMap):TFeatureMap; static;
       class function Sinusoid(const aValue:TPasLLMFloat;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray; static;
       function Embed(const aName:string;const aValues:TPasLLMFloatDynamicArray):TFeatureMap;
       function TimeCondition(const aTime:TPasLLMFloat;const aPooled,aIDs:TPasLLMFloatDynamicArray;const aClass:TPasLLMInt32):TFeatureMap;
       function Residual(const aInput,aTime:TFeatureMap;const aName:string;const aChannels:TPasLLMInt32):TFeatureMap;
       function Attention(const aInput,aContext:TFeatureMap;const aName:string;const aHeads:TPasLLMInt32):TFeatureMap;
       function Transformer(const aInput,aText:TFeatureMap;const aName:string;const aStage:TStage;const aOnlyCross:boolean):TFeatureMap;
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil;const aOriginalFile:string='');
       destructor Destroy; override;
       // A single positive or negative conditioning branch. Latents are HWC and text is token-major.
       function Predict(const aSample:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;const aTime:TPasLLMFloat;
                        const aText,aPooled,aTimeIDs:TPasLLMFloatDynamicArray;const aClass:TPasLLMInt32=-1):TPasLLMFloatDynamicArray;
       property InputChannels:TPasLLMInt32 read fInChannels;
       property OutputChannels:TPasLLMInt32 read fOutChannels;
       property LayersPerBlock:TPasLLMInt32 read fLayersPerBlock;
       property TextWidth:TPasLLMInt32 read fTextWidth;
       property XL:boolean read fXL;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.SafeTensors,PasLLM.Arch.QwenHybrid.Vision;

constructor TPasLLMStableDiffusionUNet.Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU;const aOriginalFile:string);
begin

 inherited Create;

 LoadConfig(IncludeTrailingPathDelimiter(aDirectory)+'config.json');
 if aOriginalFile<>'' then begin
  OpenOriginal(aOriginalFile,'unet',fLayersPerBlock);
 end else begin
  OpenWeights(aDirectory);
 end;
 CreateLayers(aPool,aBackend);

end;

destructor TPasLLMStableDiffusionUNet.Destroy;
begin

 fStages:=nil;

 inherited Destroy;

end;

procedure TPasLLMStableDiffusionUNet.LoadConfig(const aFileName:string);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Widths,Down,Up:TPasJSONItemArray;
    OnlyCross:TPasJSONItem;
    Stage:TPasLLMInt32;
    DownName,UpName:string;

 function Number(const aKey:string;const aDefault:TPasLLMInt32;const aStage:TPasLLMInt32=-1):TPasLLMInt32;
 var Item:TPasJSONItem;
     List:TPasJSONItemArray;
     Value:TPasLLMInt64;
 begin

  Item:=Config.Properties[aKey];
  if Item is TPasJSONItemArray then begin
   List:=Item as TPasJSONItemArray;
   if (aStage<0) or (List.Count<>length(fStages)) then begin
    raise EConvertError.Create('Invalid SDXL stage list '+aKey);
   end;
   Item:=List.Items[aStage];
  end;

  Value:=TPasJSON.GetInt64(Item,aDefault);
  if (Value<1) or (Value>(high(TPasLLMInt32) div 8)) then begin
   raise EConvertError.Create('Invalid SDXL field '+aKey);
  end;
  result:=Value;

 end;

 function HasValue(const aKey:string):boolean;
 var Item:TPasJSONItem;
 begin
  Item:=Config.Properties[aKey];
  result:=assigned(Item) and (not (Item is TPasJSONItemNull));
 end;

begin

 Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   if not (Root is TPasJSONItemObject) then begin
    raise EConvertError.Create('Missing SDXL UNet config');
   end;
   Config:=Root as TPasJSONItemObject;
   fXL:=TPasJSON.GetString(Config.Properties['addition_embed_type'])='text_time';

   // These paths change the residual, time embedding or attention equations.
   if (TPasJSON.GetString(Config.Properties['_class_name'])<>'UNet2DConditionModel') or
      ((not fXL) and HasValue('addition_embed_type')) or
      (TPasJSON.GetString(Config.Properties['mid_block_type'],'UNetMidBlock2DCrossAttn')<>'UNetMidBlock2DCrossAttn') or
      (TPasJSON.GetString(Config.Properties['time_embedding_type'],'positional')<>'positional') or
      (TPasJSON.GetString(Config.Properties['act_fn'],'silu')<>'silu') or
      (TPasJSON.GetString(Config.Properties['resnet_time_scale_shift'],'default')<>'default') or
      (not TPasJSON.GetBoolean(Config.Properties['flip_sin_to_cos'],true)) or
      (TPasJSON.GetNumber(Config.Properties['freq_shift'],0.0)<>0.0) or
      (TPasJSON.GetNumber(Config.Properties['mid_block_scale_factor'],1.0)<>1.0) or
      (TPasJSON.GetNumber(Config.Properties['resnet_out_scale_factor'],1.0)<>1.0) or
      TPasJSON.GetBoolean(Config.Properties['center_input_sample']) or TPasJSON.GetBoolean(Config.Properties['dual_cross_attention']) or
      TPasJSON.GetBoolean(Config.Properties['mid_block_only_cross_attention']) or
      TPasJSON.GetBoolean(Config.Properties['resnet_skip_time_act']) or HasValue('time_cond_proj_dim') or
      HasValue('time_embedding_act_fn') or HasValue('timestep_post_act') or HasValue('class_embed_type') or
      TPasJSON.GetBoolean(Config.Properties['class_embeddings_concat']) or HasValue('encoder_hid_dim') or HasValue('cross_attention_norm') or
      HasValue('reverse_transformer_layers_per_block') or (Number('downsample_padding',1)<>1) or
      (Number('conv_in_kernel',3)<>3) or (Number('conv_out_kernel',3)<>3) then begin
    raise EConvertError.Create('Unsupported SDXL UNet configuration');
   end;

   Widths:=Config.Properties['block_out_channels'] as TPasJSONItemArray;
   Down:=Config.Properties['down_block_types'] as TPasJSONItemArray;
   Up:=Config.Properties['up_block_types'] as TPasJSONItemArray;
   if (not assigned(Widths)) or (not assigned(Down)) or (not assigned(Up)) or
      (Widths.Count<>Down.Count) or (Widths.Count<>Up.Count) or (Widths.Count=0) or (Widths.Count>16) then begin
    raise EConvertError.Create('Invalid SDXL UNet stage configuration');
   end;

   fGroups:=Number('norm_num_groups',32);
   fNormEpsilon:=TPasJSON.GetNumber(Config.Properties['norm_eps'],1.0e-5);
   fInChannels:=Number('in_channels',4);
   fOutChannels:=Number('out_channels',4);
   fLayersPerBlock:=Number('layers_per_block',2);
   if HasValue('num_class_embeds') then begin
    fClassCount:=Number('num_class_embeds',1000);
   end;
   fTextWidth:=Number('cross_attention_dim',2048);
   if fXL then begin
    fAddedTimeWidth:=Number('addition_time_embed_dim',256);
    fAddedInputWidth:=Number('projection_class_embeddings_input_dim',2816);
   end;

   SetLength(fStages,Widths.Count);
   for Stage:=0 to high(fStages) do begin

    DownName:=TPasJSON.GetString(Down.Items[Stage]);
    UpName:=TPasJSON.GetString(Up.Items[high(fStages)-Stage]);
    fStages[Stage].DownAttention:=DownName='CrossAttnDownBlock2D';
    fStages[Stage].UpAttention:=UpName='CrossAttnUpBlock2D';
    OnlyCross:=Config.Properties['only_cross_attention'];
    if OnlyCross is TPasJSONItemArray then begin
     if TPasJSONItemArray(OnlyCross).Count<>length(fStages) then begin
      raise EConvertError.Create('Invalid U-Net only_cross_attention settings');
     end;
     OnlyCross:=TPasJSONItemArray(OnlyCross).Items[Stage];
    end;
    fStages[Stage].OnlyCross:=TPasJSON.GetBoolean(OnlyCross,false);
    if ((not fStages[Stage].DownAttention) and (DownName<>'DownBlock2D')) or
       ((not fStages[Stage].UpAttention) and (UpName<>'UpBlock2D')) then begin
     raise EConvertError.Create('Unsupported SDXL UNet stage');
    end;

    fStages[Stage].Channels:=Number('block_out_channels',0,Stage);
    fStages[Stage].Heads:=Number('attention_head_dim',8,Stage);
    fStages[Stage].Depth:=Number('transformer_layers_per_block',1,Stage);
    if ((fStages[Stage].Channels mod fStages[Stage].Heads)<>0) or ((fStages[Stage].Channels mod fGroups)<>0) then begin
     raise EConvertError.Create('Invalid SDXL group or attention width');
    end;

   end;
   fTimeWidth:=Number('time_embedding_dim',fStages[0].Channels*4);

  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;

end;

class function TPasLLMStableDiffusionUNet.Vector(const aValues:TPasLLMFloatDynamicArray):TFeatureMap;
begin
 result.Width:=1;
 result.Height:=1;
 result.Channels:=length(aValues);
 result.Values:=aValues;
end;

class procedure TPasLLMStableDiffusionUNet.AddTo(var aTarget:TFeatureMap;const aResidual:TFeatureMap);
var Index:TPasLLMInt32;
begin

 if (aTarget.Width<>aResidual.Width) or (aTarget.Height<>aResidual.Height) or (aTarget.Channels<>aResidual.Channels) then begin
  raise EArgumentException.Create('SDXL residual shape mismatch');
 end;

 for Index:=0 to high(aTarget.Values) do begin
  aTarget.Values[Index]:=aTarget.Values[Index]+aResidual.Values[Index];
 end;

end;

class function TPasLLMStableDiffusionUNet.Concatenate(const aFirst,aSecond:TFeatureMap):TFeatureMap;
var Row,Offset:TPasLLMInt32;
begin

 if (aFirst.Width<>aSecond.Width) or (aFirst.Height<>aSecond.Height) then begin
  raise EArgumentException.Create('SDXL skip shape mismatch');
 end;

 result.Width:=aFirst.Width;
 result.Height:=aFirst.Height;
 result.Channels:=aFirst.Channels+aSecond.Channels;
 SetLength(result.Values,ElementCount(result.Width,result.Height,result.Channels));

 for Row:=0 to (result.Width*result.Height)-1 do begin
  Offset:=Row*result.Channels;
  Move(aFirst.Values[Row*aFirst.Channels],result.Values[Offset],aFirst.Channels*SizeOf(TPasLLMFloat));
  Move(aSecond.Values[Row*aSecond.Channels],result.Values[Offset+aFirst.Channels],aSecond.Channels*SizeOf(TPasLLMFloat));
 end;

end;

class function TPasLLMStableDiffusionUNet.Sinusoid(const aValue:TPasLLMFloat;const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Index,Half:TPasLLMInt32;
    Angle:TPasLLMFloat;
begin

 result:=nil;
 SetLength(result,aWidth);
 Half:=aWidth div 2;

 for Index:=0 to Half-1 do begin
  Angle:=aValue*exp((-ln(10000.0)*Index)/Half);
  result[Index]:=cos(Angle);
  result[Half+Index]:=sin(Angle);
 end;

end;

function TPasLLMStableDiffusionUNet.Embed(const aName:string;const aValues:TPasLLMFloatDynamicArray):TFeatureMap;
begin

 result:=Convolve(Vector(aValues),aName+'.linear_1',fTimeWidth,1);
 ApplySiLU(result.Values);
 result:=Convolve(result,aName+'.linear_2',fTimeWidth,1);

end;

function TPasLLMStableDiffusionUNet.TimeCondition(const aTime:TPasLLMFloat;const aPooled,aIDs:TPasLLMFloatDynamicArray;const aClass:TPasLLMInt32):TFeatureMap;
var Joined,Features:TPasLLMFloatDynamicArray;
    Extra:TFeatureMap;
    Index,Offset:TPasLLMInt32;
    Embedding:TPasLLMSafeTensorsTensor;
begin

 result:=Embed('time_embedding',Sinusoid(aTime,fStages[0].Channels));
 if fClassCount>0 then begin
  Embedding:=FindWeight('class_embedding.weight');
  if (aClass<0) or (aClass>=fClassCount) or (not assigned(Embedding)) or (length(Embedding.Shape)<>2) or
     (Embedding.Shape[0]<>fClassCount) or (Embedding.Shape[1]<>fTimeWidth) then begin
   raise EArgumentException.Create('Invalid U-Net noise class or embedding');
  end;
  Features:=Embedding.ReadAsFloats(TPasLLMInt64(aClass)*fTimeWidth,fTimeWidth);
  for Index:=0 to fTimeWidth-1 do begin
   result.Values[Index]:=result.Values[Index]+Features[Index];
  end;
 end else if aClass>=0 then begin
  raise EArgumentException.Create('U-Net has no noise class embedding');
 end;
 if not fXL then begin
  if (length(aPooled)>0) or (length(aIDs)>0) then begin
   raise EArgumentException.Create('The Stable Diffusion U-Net only accepts its CLIP token states');
  end;
  ApplySiLU(result.Values);
  exit;
 end;

 if (length(aPooled)<1) or (length(aIDs)<1) or ((length(aPooled)+(TPasLLMInt64(length(aIDs))*fAddedTimeWidth))<>fAddedInputWidth) then begin
  raise EArgumentException.Create('SDXL pooled text and time IDs do not match addition embedding');
 end;

 SetLength(Joined,fAddedInputWidth);
 Move(aPooled[0],Joined[0],length(aPooled)*SizeOf(TPasLLMFloat));
 Offset:=length(aPooled);
 for Index:=0 to high(aIDs) do begin
  Features:=Sinusoid(aIDs[Index],fAddedTimeWidth);
  Move(Features[0],Joined[Offset],length(Features)*SizeOf(TPasLLMFloat));
  inc(Offset,fAddedTimeWidth);
 end;

 Extra:=Embed('add_embedding',Joined);
 AddTo(result,Extra);

 // Every ResnetBlock2D applies the same SiLU before its own time projection.
 ApplySiLU(result.Values);

end;

function TPasLLMStableDiffusionUNet.Residual(const aInput,aTime:TFeatureMap;const aName:string;const aChannels:TPasLLMInt32):TFeatureMap;
var Hidden,Condition,Skip:TFeatureMap;
    Row,Channel,Offset:TPasLLMInt32;
begin

 Hidden:=Normalize(aInput,aName+'.norm1',fNormEpsilon);
 ApplySiLU(Hidden.Values);
 Hidden:=Convolve(Hidden,aName+'.conv1',aChannels,3);

 Condition:=Convolve(aTime,aName+'.time_emb_proj',aChannels,1);
 for Row:=0 to (Hidden.Width*Hidden.Height)-1 do begin
  Offset:=Row*aChannels;
  for Channel:=0 to aChannels-1 do begin
   Hidden.Values[Offset+Channel]:=Hidden.Values[Offset+Channel]+Condition.Values[Channel];
  end;
 end;

 Hidden:=Normalize(Hidden,aName+'.norm2',fNormEpsilon);
 ApplySiLU(Hidden.Values);
 result:=Convolve(Hidden,aName+'.conv2',aChannels,3);

 if aInput.Channels<>aChannels then begin
  Skip:=Convolve(aInput,aName+'.conv_shortcut',aChannels,1);
 end else begin
  Skip:=aInput;
 end;
 AddTo(result,Skip);

end;


function TPasLLMStableDiffusionUNet.Attention(const aInput,aContext:TFeatureMap;const aName:string;
                                             const aHeads:TPasLLMInt32):TFeatureMap;
var Queries,Keys,Values,Attended:TFeatureMap;
begin

 Queries:=Convolve(aInput,aName+'.to_q',aInput.Channels,1,1,false);
 Keys:=Convolve(aContext,aName+'.to_k',aInput.Channels,1,1,false);
 Values:=Convolve(aContext,aName+'.to_v',aInput.Channels,1,1,false);

 Attended:=AttentionRows(Queries,Keys,Values,aHeads);
 result:=Convolve(Attended,aName+'.to_out.0',aInput.Channels,1);

end;

function TPasLLMStableDiffusionUNet.Transformer(const aInput,aText:TFeatureMap;const aName:string;const aStage:TStage;const aOnlyCross:boolean):TFeatureMap;
var Hidden,Normalized,Branch,Projected,Gated:TFeatureMap;
    Layer,Row,Column,Offset:TPasLLMInt32;
    Prefix:string;
begin

 Hidden:=Normalize(aInput,aName+'.norm');
 Hidden:=Convolve(Hidden,aName+'.proj_in',aStage.Channels,1);

 for Layer:=0 to aStage.Depth-1 do begin

  // Upscaling also conditions the first attention on text in the designated resolution stages.
  Prefix:=aName+'.transformer_blocks.'+IntToStr(Layer);
  Normalized:=RowNorm(Hidden,Prefix+'.norm1');
  if aOnlyCross then begin
   Branch:=Attention(Normalized,aText,Prefix+'.attn1',aStage.Heads);
  end else begin
   Branch:=Attention(Normalized,Normalized,Prefix+'.attn1',aStage.Heads);
  end;
  AddTo(Hidden,Branch);

  Normalized:=RowNorm(Hidden,Prefix+'.norm2');
  Branch:=Attention(Normalized,aText,Prefix+'.attn2',aStage.Heads);
  AddTo(Hidden,Branch);

  // GEGLU splits the projection into a value half and a Gaussian-gated half.
  Normalized:=RowNorm(Hidden,Prefix+'.norm3');
  Projected:=Convolve(Normalized,Prefix+'.ff.net.0.proj',aStage.Channels*8,1);
  Gated.Width:=Projected.Width;
  Gated.Height:=Projected.Height;
  Gated.Channels:=Projected.Channels div 2;
  SetLength(Gated.Values,ElementCount(Gated.Width,Gated.Height,Gated.Channels));

  for Row:=0 to (Gated.Width*Gated.Height)-1 do begin
   Offset:=Row*Projected.Channels;
   for Column:=0 to Gated.Channels-1 do begin
    Gated.Values[(Row*Gated.Channels)+Column]:=Projected.Values[Offset+Column]*
                                              PasLLMVisionGELU(Projected.Values[(Offset+Gated.Channels)+Column]);
   end;
  end;

  Branch:=Convolve(Gated,Prefix+'.ff.net.2',aStage.Channels,1);
  AddTo(Hidden,Branch);

 end;

 result:=Convolve(Hidden,aName+'.proj_out',aInput.Channels,1);
 AddTo(result,aInput);

end;

function TPasLLMStableDiffusionUNet.Predict(const aSample:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32;
                                           const aTime:TPasLLMFloat;const aText,aPooled,aTimeIDs:TPasLLMFloatDynamicArray;
                                           const aClass:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Hidden,Time,Text:TFeatureMap;
    Skips:TFeatureMaps;
    Stage,Layer,Count:TPasLLMInt32;
    Prefix:string;

 procedure Push;
 begin
  Skips[Count]:=Hidden;
  inc(Count);
 end;

begin

 if (length(aSample)<>ElementCount(aWidth,aHeight,fInChannels)) or (length(aText)=0) or
    ((length(aText) mod fTextWidth)<>0) then begin
  raise EArgumentException.Create('Invalid SDXL latent or text dimensions');
 end;

 Hidden.Values:=aSample;
 Hidden.Width:=aWidth;
 Hidden.Height:=aHeight;
 Hidden.Channels:=fInChannels;

 Text.Values:=aText;
 Text.Width:=length(aText) div fTextWidth;
 Text.Height:=1;
 Text.Channels:=fTextWidth;
 Time:=TimeCondition(aTime,aPooled,aTimeIDs,aClass);

 // Keep exactly the conv-in, ResNet outputs and downsample outputs consumed by the up path.
 Count:=0;
 SetLength(Skips,ElementCount(length(fStages),fLayersPerBlock+1,1));
 Hidden:=Convolve(Hidden,'conv_in',fStages[0].Channels,3);
 Push;

 for Stage:=0 to high(fStages) do begin

  Prefix:='down_blocks.'+IntToStr(Stage);
  for Layer:=0 to fLayersPerBlock-1 do begin
   Hidden:=Residual(Hidden,Time,Prefix+'.resnets.'+IntToStr(Layer),fStages[Stage].Channels);
   if fStages[Stage].DownAttention then begin
    Hidden:=Transformer(Hidden,Text,Prefix+'.attentions.'+IntToStr(Layer),fStages[Stage],fStages[Stage].OnlyCross);
   end;
   Push;
  end;

  if Stage<high(fStages) then begin
   Hidden:=Convolve(Hidden,Prefix+'.downsamplers.0.conv',fStages[Stage].Channels,3,2);
   Push;
  end;

 end;

 Stage:=high(fStages);
 Hidden:=Residual(Hidden,Time,'mid_block.resnets.0',fStages[Stage].Channels);
 Hidden:=Transformer(Hidden,Text,'mid_block.attentions.0',fStages[Stage],false);
 Hidden:=Residual(Hidden,Time,'mid_block.resnets.1',fStages[Stage].Channels);

 for Stage:=high(fStages) downto 0 do begin

  Prefix:='up_blocks.'+IntToStr(high(fStages)-Stage);
  for Layer:=0 to fLayersPerBlock do begin
   dec(Count);
   Hidden:=Concatenate(Hidden,Skips[Count]);
   Skips[Count]:=Default(TFeatureMap);

   Hidden:=Residual(Hidden,Time,Prefix+'.resnets.'+IntToStr(Layer),fStages[Stage].Channels);
   if fStages[Stage].UpAttention then begin
    Hidden:=Transformer(Hidden,Text,Prefix+'.attentions.'+IntToStr(Layer),fStages[Stage],fStages[Stage].OnlyCross);
   end;
  end;

  if Stage>0 then begin
   // The next skip supplies the requested upsample extent, including odd rectangular inputs.
   Hidden:=ResizeNearest(Hidden,Skips[Count-1].Width,Skips[Count-1].Height);
   Hidden:=Convolve(Hidden,Prefix+'.upsamplers.0.conv',fStages[Stage].Channels,3);
  end;

 end;

 Hidden:=Normalize(Hidden,'conv_norm_out',fNormEpsilon);
 ApplySiLU(Hidden.Values);
 Hidden:=Convolve(Hidden,'conv_out',fOutChannels,3);
 result:=Hidden.Values;

end;

end.
