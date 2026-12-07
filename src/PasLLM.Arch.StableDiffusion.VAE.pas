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
unit PasLLM.Arch.StableDiffusion.VAE;
{$i PasLLM.inc}

interface

uses PasMP,PasLLM.Types,PasLLM.Image,PasLLM.Backend.GPU,PasLLM.Arch.StableDiffusion.Layers;

type { TPasLLMStableDiffusionVAEDecoder }
     TPasLLMStableDiffusionVAEDecoder=class(TPasLLMStableDiffusionLayers)
      private
       // Names the feature map of the base class here, as Delphi does not resolve nested types of an ancestor
       type TFeatureMap=TPasLLMStableDiffusionLayers.TFeatureMap;
      private
       fBlockChannels:TPasLLMInt32DynamicArray;
       fEncoderChannels:TPasLLMInt32DynamicArray;
       fLatentChannels:TPasLLMInt32;
       fScaleFactor:TPasLLMInt32;
       fLayersPerBlock:TPasLLMInt32;
       fScaling:TPasLLMFloat;
       fShift:TPasLLMFloat;
       fLatentsMean:TPasLLMFloatDynamicArray;
       fLatentsStd:TPasLLMFloatDynamicArray;
       fPostQuant:boolean;
       fQuant:boolean;
       fMidAttention:boolean;
       fLDM:boolean;
       function LayerName(const aDiffusers,aLDM:string):string;
       procedure LoadConfig(const aFileName:string);
       function Residual(const aInput:TFeatureMap;const aName:string;const aChannels:TPasLLMInt32):TFeatureMap;
       function Attend(const aInput:TFeatureMap;const aName:string):TFeatureMap;
      public
       constructor Create(const aDirectory:string;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil;const aOriginalFile:string='');
       // Original LDM weights include the decoder namespace. Block widths follow encoder order.
       constructor CreateLDM(const aCheckpoint:string;const aBlockChannels:array of TPasLLMInt32;
                             const aLatentChannels,aLayersPerBlock,aGroups:TPasLLMInt32;
                             const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil);
       destructor Destroy; override;
       // Both tensors use interleaved HWC layout. Decode returns the raw floating-point RGB sample.
       function Decode(const aLatents:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
       // The first half of each HWC output row holds the posterior mean, the second the log variance.
       function EncodeMoments(const aRGB:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function EncodeImageMoments(const aSource:TPasLLMImagePixels;const aMask:TPasLLMUInt8DynamicArray=nil):TPasLLMFloatDynamicArray;
       function EncodeLDMMoments(const aRGB:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function SamplePosterior(const aMoments,aNoise:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       property LatentChannels:TPasLLMInt32 read fLatentChannels;
       property ScaleFactor:TPasLLMInt32 read fScaleFactor;
     end;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.SafeTensors;

constructor TPasLLMStableDiffusionVAEDecoder.Create(const aDirectory:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU;const aOriginalFile:string);
begin

 inherited Create;

 LoadConfig(IncludeTrailingPathDelimiter(aDirectory)+'config.json');
 if aOriginalFile<>'' then begin
  fLDM:=true;
  OpenOriginal(aOriginalFile,'vae');
 end else begin
  OpenWeights(aDirectory);
 end;
 CreateLayers(aPool,aBackend);

end;

constructor TPasLLMStableDiffusionVAEDecoder.CreateLDM(const aCheckpoint:string;const aBlockChannels:array of TPasLLMInt32;
                                                      const aLatentChannels,aLayersPerBlock,aGroups:TPasLLMInt32;
                                                      const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
var Stage:TPasLLMInt32;
begin

 inherited Create;

 if (length(aBlockChannels)<1) or (length(aBlockChannels)>16) or (aLatentChannels<1) or
    (aLayersPerBlock<1) or (aGroups<1) then begin
  raise EArgumentException.Create('Invalid LDM VAE decoder dimensions');
 end;

 // This entry point receives raw convolutional latents after the caller's model-specific normalization.
 fLDM:=true;
 fQuant:=true;
 fPostQuant:=true;
 fMidAttention:=true;
 fScaling:=1.0;
 fGroups:=aGroups;
 fLatentChannels:=aLatentChannels;
 fLayersPerBlock:=aLayersPerBlock;
 fScaleFactor:=1 shl high(aBlockChannels);

 SetLength(fBlockChannels,length(aBlockChannels));
 SetLength(fEncoderChannels,length(aBlockChannels));
 for Stage:=0 to high(aBlockChannels) do begin
  if (aBlockChannels[Stage]<aGroups) or ((aBlockChannels[Stage] mod aGroups)<>0) then begin
   raise EArgumentException.Create('Invalid LDM VAE decoder group width');
  end;
  fBlockChannels[high(aBlockChannels)-Stage]:=aBlockChannels[Stage];
  fEncoderChannels[Stage]:=aBlockChannels[Stage];
 end;

 fWeights:=TPasLLMSafeTensorsCheckpoint.Create(aCheckpoint);
 CreateLayers(aPool,aBackend);

end;

function TPasLLMStableDiffusionVAEDecoder.LayerName(const aDiffusers,aLDM:string):string;
begin
 if fLDM then begin
  result:=aLDM;
 end else begin
  result:=aDiffusers;
 end;
end;

destructor TPasLLMStableDiffusionVAEDecoder.Destroy;
begin

 inherited Destroy;

end;

procedure TPasLLMStableDiffusionVAEDecoder.LoadConfig(const aFileName:string);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Channels,Blocks:TPasJSONItemArray;
    Index:TPasLLMInt32;
    Flux2:boolean;

 function ReadInt(const aItem:TPasJSONItem;const aDefault:TPasLLMInt32):TPasLLMInt32;
 var Value:TPasLLMInt64;
 begin

  Value:=TPasJSON.GetInt64(aItem,aDefault);
  if (Value<=0) or (Value>high(TPasLLMInt32)) then begin
   raise EConvertError.Create('Invalid VAE channel or layer count');
  end;

  result:=Value;

 end;

 function ReadLatentVector(const aKey:string):TPasLLMFloatDynamicArray;
 var Item:TPasJSONItem;
     Vector:TPasJSONItemArray;
     Channel:TPasLLMInt32;
 begin

  result:=nil;
  Item:=Config.Properties[aKey];
  if (not assigned(Item)) or (Item is TPasJSONItemNull) then begin
   exit;
  end;

  Vector:=Item as TPasJSONItemArray;
  if Vector.Count<>fLatentChannels then begin
   raise EConvertError.Create('Invalid VAE '+aKey);
  end;

  SetLength(result,fLatentChannels);
  for Channel:=0 to fLatentChannels-1 do begin
   result[Channel]:=TPasJSON.GetNumber(Vector.Items[Channel]);
  end;

 end;

begin

 Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   Flux2:=TPasJSON.GetString(Config.Properties['_class_name'])='AutoencoderKLFlux2';
   if ((not Flux2) and (TPasJSON.GetString(Config.Properties['_class_name'])<>'AutoencoderKL')) or
      (TPasJSON.GetString(Config.Properties['act_fn'],'silu')<>'silu') or
      (ReadInt(Config.Properties['out_channels'],3)<>3) then begin
    raise EConvertError.Create('Expected an RGB AutoencoderKL with SiLU activation');
   end;

   fLatentChannels:=ReadInt(Config.Properties['latent_channels'],4);
   fGroups:=ReadInt(Config.Properties['norm_num_groups'],32);
   fLayersPerBlock:=ReadInt(Config.Properties['layers_per_block'],1);
   fPostQuant:=TPasJSON.GetBoolean(Config.Properties['use_post_quant_conv'],true);
   fQuant:=TPasJSON.GetBoolean(Config.Properties['use_quant_conv'],true);
   fMidAttention:=TPasJSON.GetBoolean(Config.Properties['mid_block_add_attention'],true);

   if Flux2 then begin
    // FLUX.2 undoes patch packing and channel batch normalization before entering the convolutional decoder.
    fScaling:=1.0;
   end else begin
    fScaling:=TPasJSON.GetNumber(Config.Properties['scaling_factor'],0.18215);
   end;
   fShift:=TPasJSON.GetNumber(Config.Properties['shift_factor'],0.0);
   fLatentsMean:=ReadLatentVector('latents_mean');
   fLatentsStd:=ReadLatentVector('latents_std');

   if (fScaling<=0.0) or (length(fLatentsMean)<>length(fLatentsStd)) then begin
    raise EConvertError.Create('Invalid VAE latent distribution');
   end;

   Channels:=Config.Properties['block_out_channels'] as TPasJSONItemArray;
   Blocks:=Config.Properties['down_block_types'] as TPasJSONItemArray;
   if assigned(Channels) and assigned(Blocks) and (Channels.Count=Blocks.Count) and
      (Channels.Count>0) and (Channels.Count<=16) and (ReadInt(Config.Properties['in_channels'],3)=3) then begin
    SetLength(fEncoderChannels,Channels.Count);
    for Index:=0 to Channels.Count-1 do begin
     fEncoderChannels[Index]:=ReadInt(Channels.Items[Index],0);
     if ((fEncoderChannels[Index] mod fGroups)<>0) or (TPasJSON.GetString(Blocks.Items[Index])<>'DownEncoderBlock2D') then begin
      fEncoderChannels:=nil;
      break;
     end;
    end;
   end;

   if Flux2 and (Config.Properties['decoder_block_out_channels'] is TPasJSONItemArray) then begin
    Channels:=Config.Properties['decoder_block_out_channels'] as TPasJSONItemArray;
   end;
   Blocks:=Config.Properties['up_block_types'] as TPasJSONItemArray;
   if (not assigned(Channels)) or (not assigned(Blocks)) or (Channels.Count<>Blocks.Count) or
      (Channels.Count=0) or (Channels.Count>16) then begin
    raise EConvertError.Create('Invalid VAE decoder blocks');
   end;

   fScaleFactor:=1 shl (Channels.Count-1);
   SetLength(fBlockChannels,Channels.Count);

   for Index:=0 to Channels.Count-1 do begin
    fBlockChannels[Index]:=ReadInt(Channels.Items[Channels.Count-1-Index],0);
    if ((fBlockChannels[Index] mod fGroups)<>0) or
       (TPasJSON.GetString(Blocks.Items[Index])<>'UpDecoderBlock2D') then begin
     raise EConvertError.Create('Unsupported VAE decoder block');
    end;
   end;

  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;

end;

function TPasLLMStableDiffusionVAEDecoder.Residual(const aInput:TFeatureMap;const aName:string;
                                                  const aChannels:TPasLLMInt32):TFeatureMap;
var Hidden,Skip:TFeatureMap;
    Index:TPasLLMInt32;
begin

 Hidden:=Normalize(aInput,aName+'.norm1');
 ApplySiLU(Hidden.Values);
 Hidden:=Convolve(Hidden,aName+'.conv1',aChannels,3);

 Hidden:=Normalize(Hidden,aName+'.norm2');
 ApplySiLU(Hidden.Values);
 result:=Convolve(Hidden,aName+'.conv2',aChannels,3);

 if aInput.Channels<>aChannels then begin
  Skip:=Convolve(aInput,aName+LayerName('.conv_shortcut','.nin_shortcut'),aChannels,1);
 end else begin
  Skip:=aInput;
 end;

 for Index:=0 to length(result.Values)-1 do begin
  result.Values[Index]:=result.Values[Index]+Skip.Values[Index];
 end;

end;

function TPasLLMStableDiffusionVAEDecoder.Attend(const aInput:TFeatureMap;const aName:string):TFeatureMap;
var Hidden,Queries,Keys,Values,Context:TFeatureMap;
    Index:TPasLLMInt32;
begin

 Hidden:=Normalize(aInput,aName+LayerName('.group_norm','.norm'));
 Queries:=Convolve(Hidden,aName+LayerName('.to_q','.q'),aInput.Channels,1);
 Keys:=Convolve(Hidden,aName+LayerName('.to_k','.k'),aInput.Channels,1);
 Values:=Convolve(Hidden,aName+LayerName('.to_v','.v'),aInput.Channels,1);

 Context:=AttentionRows(Queries,Keys,Values,1);

 result:=Convolve(Context,aName+LayerName('.to_out.0','.proj_out'),aInput.Channels,1);
 for Index:=0 to length(result.Values)-1 do begin
  result.Values[Index]:=result.Values[Index]+aInput.Values[Index];
 end;

end;

function TPasLLMStableDiffusionVAEDecoder.EncodeMoments(const aRGB:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Hidden:TFeatureMap;
    Stage,Layer,Channels:TPasLLMInt32;
    Prefix:string;
begin

 if (length(fEncoderChannels)<>length(fBlockChannels)) or ((aWidth mod fScaleFactor)<>0) or ((aHeight mod fScaleFactor)<>0) or
    (length(aRGB)<>ElementCount(aWidth,aHeight,3)) then begin
  raise EArgumentException.Create('Expected aligned RGB input and compatible VAE encoder blocks');
 end;

 Hidden.Width:=aWidth;
 Hidden.Height:=aHeight;
 Hidden.Channels:=3;
 Hidden.Values:=aRGB;
 Hidden:=Convolve(Hidden,'encoder.conv_in',fEncoderChannels[0],3);

 for Stage:=0 to high(fEncoderChannels) do begin
  Prefix:=LayerName('encoder.down_blocks.','encoder.down.')+IntToStr(Stage);
  Channels:=fEncoderChannels[Stage];
  for Layer:=0 to fLayersPerBlock-1 do begin
   Hidden:=Residual(Hidden,Prefix+LayerName('.resnets.','.block.')+IntToStr(Layer),Channels);
  end;

  if Stage<high(fEncoderChannels) then begin
   Hidden:=Convolve(Hidden,Prefix+LayerName('.downsamplers.0.conv','.downsample.conv'),Channels,3,2,true,true);
  end;
 end;

 Channels:=fEncoderChannels[high(fEncoderChannels)];
 Hidden:=Residual(Hidden,LayerName('encoder.mid_block.resnets.0','encoder.mid.block_1'),Channels);
 if fMidAttention then begin
  Hidden:=Attend(Hidden,LayerName('encoder.mid_block.attentions.0','encoder.mid.attn_1'));
 end;
 Hidden:=Residual(Hidden,LayerName('encoder.mid_block.resnets.1','encoder.mid.block_2'),Channels);
 Hidden:=Normalize(Hidden,LayerName('encoder.conv_norm_out','encoder.norm_out'));
 ApplySiLU(Hidden.Values);

 Channels:=ElementCount(fLatentChannels,2,1);
 Hidden:=Convolve(Hidden,'encoder.conv_out',Channels,3);
 if fQuant then begin
  Hidden:=Convolve(Hidden,LayerName('quant_conv','encoder.quant_conv'),Channels,1);
 end;
 result:=Hidden.Values;

end;

function TPasLLMStableDiffusionVAEDecoder.EncodeLDMMoments(const aRGB:TPasLLMFloatDynamicArray;const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 result:=EncodeMoments(aRGB,aWidth,aHeight);
end;

function TPasLLMStableDiffusionVAEDecoder.EncodeImageMoments(const aSource:TPasLLMImagePixels;const aMask:TPasLLMUInt8DynamicArray):TPasLLMFloatDynamicArray;
var RGB:TPasLLMFloatDynamicArray;
    Pixel,Channel:TPasLLMSizeInt;
begin

 aSource.Validate;
 if (length(aMask)>0) and (length(aMask)<>(length(aSource.RGBA) div 4)) then begin
  raise EArgumentException.Create('Expected one grayscale mask value per VAE input pixel');
 end;

 SetLength(RGB,PasLLMImageValueCount(aSource.Width,aSource.Height,3,SizeOf(TPasLLMFloat)));
 for Pixel:=0 to (length(RGB) div 3)-1 do begin
  if (length(aMask)=0) or (aMask[Pixel]<128) then begin
   for Channel:=0 to 2 do begin
    RGB[(Pixel*3)+Channel]:=((aSource.RGBA[(Pixel*4)+Channel]/255.0)*2.0)-1.0;
   end;
  end;
 end;

 result:=EncodeMoments(RGB,aSource.Width,aSource.Height);

end;

function TPasLLMStableDiffusionVAEDecoder.SamplePosterior(const aMoments,aNoise:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Index,Offset,Channel:TPasLLMSizeInt;
    Mean,LogVar,Value:TPasLLMFloat;
begin

 result:=nil;
 if (length(aNoise)=0) or ((length(aNoise) mod fLatentChannels)<>0) or
    (length(aNoise)<>(length(aMoments) div 2)) or odd(length(aMoments)) then begin
  raise EArgumentException.Create('Invalid VAE Gaussian posterior dimensions');
 end;

 SetLength(result,length(aNoise));
 for Index:=0 to high(aNoise) do begin
  Channel:=Index mod fLatentChannels;
  Offset:=((Index-Channel)*2)+Channel;
  Mean:=aMoments[Offset];
  LogVar:=max(-30.0,min(20.0,aMoments[Offset+fLatentChannels]));
  Value:=Mean+(exp(0.5*LogVar)*aNoise[Index]);

  if length(fLatentsMean)>0 then begin
   result[Index]:=((Value-fLatentsMean[Channel])*fScaling)/fLatentsStd[Channel];
  end else begin
   result[Index]:=(Value-fShift)*fScaling;
  end;
 end;

end;

function TPasLLMStableDiffusionVAEDecoder.Decode(const aLatents:TPasLLMFloatDynamicArray;
                                                const aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Hidden:TFeatureMap;
    Index,Channel,Stage,Layer:TPasLLMInt32;
    Prefix:string;
begin

 if length(aLatents)<>ElementCount(aWidth,aHeight,fLatentChannels) then begin
  raise EArgumentException.Create('VAE latent length differs from its dimensions');
 end;
 ElementCount(ElementCount(aWidth,fScaleFactor,1),ElementCount(aHeight,fScaleFactor,1),3);

 Hidden.Width:=aWidth;
 Hidden.Height:=aHeight;
 Hidden.Channels:=fLatentChannels;
 SetLength(Hidden.Values,length(aLatents));

 if length(fLatentsMean)>0 then begin
  for Index:=0 to length(aLatents)-1 do begin
   Channel:=Index mod fLatentChannels;
   Hidden.Values[Index]:=(aLatents[Index]*fLatentsStd[Channel]/fScaling)+fLatentsMean[Channel];
  end;
 end else begin
  for Index:=0 to length(aLatents)-1 do begin
   Hidden.Values[Index]:=(aLatents[Index]/fScaling)+fShift;
  end;
 end;

 if fPostQuant then begin
  Hidden:=Convolve(Hidden,LayerName('post_quant_conv','decoder.post_quant_conv'),fLatentChannels,1);
 end;

 Hidden:=Convolve(Hidden,'decoder.conv_in',fBlockChannels[0],3);
 Hidden:=Residual(Hidden,LayerName('decoder.mid_block.resnets.0','decoder.mid.block_1'),fBlockChannels[0]);
 if fMidAttention then begin
  Hidden:=Attend(Hidden,LayerName('decoder.mid_block.attentions.0','decoder.mid.attn_1'));
 end;
 Hidden:=Residual(Hidden,LayerName('decoder.mid_block.resnets.1','decoder.mid.block_2'),fBlockChannels[0]);

 for Stage:=0 to high(fBlockChannels) do begin

  Prefix:=LayerName('decoder.up_blocks.'+IntToStr(Stage),'decoder.up.'+IntToStr(high(fBlockChannels)-Stage));
  for Layer:=0 to fLayersPerBlock do begin
   Hidden:=Residual(Hidden,Prefix+LayerName('.resnets.','.block.')+IntToStr(Layer),fBlockChannels[Stage]);
  end;

  if Stage<high(fBlockChannels) then begin
   Hidden:=Upsample(Hidden);
   Hidden:=Convolve(Hidden,Prefix+LayerName('.upsamplers.0.conv','.upsample.conv'),fBlockChannels[Stage],3);
  end;

 end;

 Hidden:=Normalize(Hidden,LayerName('decoder.conv_norm_out','decoder.norm_out'));
 ApplySiLU(Hidden.Values);
 Hidden:=Convolve(Hidden,'decoder.conv_out',3,3);
 result:=Hidden.Values;

end;

end.
