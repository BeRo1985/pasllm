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
unit PasLLM.Image.Generation;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image,PasLLM.Arch.ZImage,PasLLM.Arch.MOSSImage;

type TPasLLMZImageRequest=record
      Directory:string;
      Prompt:TPasLLMUTF8String;
      NegativePrompt:TPasLLMUTF8String;
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
      Seed:TPasLLMUInt64;
      Sampling:TPasLLMZImageSampling;
      InitialNoise:TPasLLMFloatDynamicArray;
      class function Defaults(const aDirectory:string;const aVariant:TPasLLMZImageVariant):TPasLLMZImageRequest; static;
     end;

     TPasLLMImageModel=(ZImage,ZImageTurbo,MOSSImage,StableDiffusion,SDXL,QwenImage,QwenImage21,
                        Flux3KleinBase,Flux3Klein,SD3Medium,SD35Medium,SD35Large,SD35LargeTurbo,SDXLTurbo,QwenImageLayered,
                        QwenImageEdit,QwenImageEditPlus,StableDiffusionX4);

     // Zero dimensions and step count, and negative guidance, select the checkpoint family's defaults.
     TPasLLMImageRequest=record
      Model:TPasLLMImageModel;
      Directory:string;
      OriginalFile:string;
      Prompt:TPasLLMUTF8String;
      NegativePrompt:TPasLLMUTF8String;
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
      Steps:TPasLLMInt32;
      Guidance:TPasLLMFloat;
      Seed:TPasLLMUInt64;
      InitialNoise:TPasLLMFloatDynamicArray;
      Layout:TPasLLMMOSSLayout;
      BoxesJSON:TPasLLMUTF8String;
      UpsamplerDirectory:string;
      References:TPasLLMImageLayers;
      LayerCount:TPasLLMInt32;
      EnglishLayerCaption:boolean;
      ReferenceResolution:TPasLLMInt32;
      Source:TPasLLMImagePixels;
      Mask:TPasLLMUInt8DynamicArray;
      Strength:TPasLLMFloat;
      RefinerDirectory:string;
      RefinerOriginalFile:string;
      RefinerStart:TPasLLMFloat;
      LoRAFile:string;
      LoRAStrength:TPasLLMFloat;
      ControlDirectory:string;
      ControlImage:TPasLLMImagePixels;
      ControlScale:TPasLLMFloat;
      ControlPosteriorNoise:TPasLLMFloatDynamicArray;
      DepthMap:TPasLLMFloatDynamicArray;
      DepthWidth:TPasLLMInt32;
      DepthHeight:TPasLLMInt32;
      UpscaleNoiseLevel:TPasLLMInt32;
      class function Defaults(const aModel:TPasLLMImageModel):TPasLLMImageRequest; static;
     end;

const PasLLMImageModelNames:array[TPasLLMImageModel] of string=
       ('z-image','z-image-turbo','moss-image','stable-diffusion','sdxl','qwen-image','qwen-image-2.1',
        'flux3-klein-base','flux3-klein','sd3-medium','sd3.5-medium','sd3.5-large','sd3.5-large-turbo','sdxl-turbo',
        'qwen-image-layered','qwen-image-edit','qwen-image-edit-plus','sd-x4');

function PasLLMGenerateZImage(const aRequest:TPasLLMZImageRequest;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
function PasLLMGenerateImage(const aRequest:TPasLLMImageRequest;const aExecution:TPasLLMImageExecution):TPasLLMImageLayers;

implementation

uses SysUtils,Math,PasLLM.Image.Qwen3,PasLLM.Arch.ZImage.Transformer,PasLLM.Arch.StableDiffusion.VAE,
     PasLLM.Arch.MOSSImage.Pipeline,PasLLM.Arch.StableDiffusion.Pipeline,PasLLM.Arch.QwenImage.Pipeline,
     PasLLM.Arch.QwenImage.Prompt,PasLLM.Arch.Flux3Image.Pipeline,PasLLM.Arch.StableDiffusion.Flow;

class function TPasLLMZImageRequest.Defaults(const aDirectory:string;const aVariant:TPasLLMZImageVariant):TPasLLMZImageRequest;
begin
 result:=Default(TPasLLMZImageRequest);
 result.Directory:=aDirectory;
 result.Width:=1024;
 result.Height:=1024;
 result.Sampling:=TPasLLMZImageSampling.Defaults(aVariant);
 result.Seed:=42;
end;

function PasLLMGenerateZImage(const aRequest:TPasLLMZImageRequest;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
var Directory:string;
    Encoder:TPasLLMImageQwen3;
    Transformer:TPasLLMZImageTransformer;
    Decoder:TPasLLMStableDiffusionVAEDecoder;
    Positive,Negative,Latents,RGB:TPasLLMFloatDynamicArray;
    Width,Height,Prompts:TPasLLMInt32;

begin

 Directory:=IncludeTrailingPathDelimiter(aRequest.Directory);
 PasLLMImageValueCount(aRequest.Width,aRequest.Height,4,1);
 if ((aRequest.Width mod 16)<>0) or ((aRequest.Height mod 16)<>0) then begin
  raise EPasLLMImage.Create('Z-Image pixel dimensions must be multiples of 16');
 end;
 Width:=aRequest.Width div 8;
 Height:=aRequest.Height div 8;

 // Prompt embeddings survive the switch from the text encoder to the denoiser.
 Prompts:=1+ord(aRequest.Sampling.Guidance>0);
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,0,Prompts);
 Encoder:=TPasLLMImageQwen3.Create(Directory+'text_encoder',Directory+'tokenizer'+PathDelim+'tokenizer.json',
                                   aExecution.Pool,aExecution.TextEncoder);
 try
  Positive:=Encoder.Hidden(Encoder.PromptIDs(aRequest.Prompt,512),[Encoder.Depth-1]);
  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,1,Prompts);
  if Prompts=2 then begin
   Negative:=Encoder.Hidden(Encoder.PromptIDs(aRequest.NegativePrompt,512),[Encoder.Depth-1]);
   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,2,Prompts);
  end;
 finally
  Encoder.Free;
 end;

 Transformer:=TPasLLMZImageTransformer.Create(Directory+'transformer',aExecution.Pool,aExecution.Denoiser);
 try
  Latents:=PasLLMZImageSample(Width,Height,Transformer.Channels,aRequest.Seed,aRequest.InitialNoise,Positive,Negative,
                              aRequest.Sampling,Transformer.Predict,aExecution.Progress);
 finally
  Transformer.Free;
 end;

 // Release the text states before allocating the high-resolution decoder feature maps.
 Positive:=nil;
 Negative:=nil;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,0,1);
 Decoder:=TPasLLMStableDiffusionVAEDecoder.Create(Directory+'vae',aExecution.Pool,aExecution.Decoder);
 try
  if Decoder.ScaleFactor<>8 then begin
   raise EPasLLMImage.Create('Expected a Z-Image VAE with eightfold upsampling');
  end;
  RGB:=Decoder.Decode(Latents,Width,Height);
 finally
  Decoder.Free;
 end;
 result:=TPasLLMImagePixels.FromDecoder(RGB,aRequest.Width,aRequest.Height);
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,1,1);

end;

class function TPasLLMImageRequest.Defaults(const aModel:TPasLLMImageModel):TPasLLMImageRequest;
begin
 result:=Default(TPasLLMImageRequest);
 result.Model:=aModel;
 result.Guidance:=-1.0;
 result.Strength:=0.8;
 result.RefinerStart:=0.8;
 result.ControlScale:=1.0;
 result.LoRAStrength:=1.0;
 result.UpscaleNoiseLevel:=20;
 if aModel=TPasLLMImageModel.QwenImageLayered then begin
  result.LayerCount:=4;
  result.ReferenceResolution:=640;
 end else if aModel=TPasLLMImageModel.QwenImage21 then begin
  result.ReferenceResolution:=1024;
 end;
 result.Seed:=42;
end;

function PasLLMGenerateImage(const aRequest:TPasLLMImageRequest;const aExecution:TPasLLMImageExecution):TPasLLMImageLayers;
var ZImage:TPasLLMZImageRequest;
    MOSS:TPasLLMMOSSImageRequest;
    SD:TPasLLMStableDiffusionRequest;
    SD3:TPasLLMStableDiffusion3Request;
    Flux:TPasLLMFlux3ImageRequest;
    Rewrite:TPasLLMQwenImageRewriteResult;
    Prompt:TPasLLMUTF8String;
    Width,Height,Steps,RewriteWidth,RewriteHeight:TPasLLMInt32;
    Guidance:TPasLLMFloat;
    Pixel:TPasLLMSizeInt;

 procedure ApplyOptions(var aWidth,aHeight,aSteps:TPasLLMInt32;var aGuidance:TPasLLMFloat);
 begin
  if aRequest.Width>0 then begin
   aWidth:=aRequest.Width;
  end;
  if aRequest.Height>0 then begin
   aHeight:=aRequest.Height;
  end;
  if aRequest.Steps>0 then begin
   aSteps:=aRequest.Steps;
  end;
  if aRequest.Guidance>=0 then begin
   aGuidance:=aRequest.Guidance;
  end;
 end;

begin

 if (aRequest.Directory='') or (aRequest.Width<0) or (aRequest.Height<0) or (aRequest.Steps<0) or
    IsNan(aRequest.Guidance) or IsInfinite(aRequest.Guidance) or
    ((aRequest.Guidance<0) and (aRequest.Guidance<>-1)) then begin
  raise EPasLLMImage.Create('Invalid image generation options');
 end;
 if (length(aRequest.Layout.Items)>0) and (aRequest.Model<>TPasLLMImageModel.MOSSImage) then begin
  raise EPasLLMImage.Create('This checkpoint does not accept a MOSS layout');
 end;
 if (aRequest.BoxesJSON<>'') and (not (aRequest.Model in [TPasLLMImageModel.Flux3KleinBase,TPasLLMImageModel.Flux3Klein])) then begin
  raise EPasLLMImage.Create('This pipeline does not accept FLUX bounding boxes');
 end;
 if (aRequest.UpsamplerDirectory<>'') and (not (aRequest.Model in [TPasLLMImageModel.Flux3KleinBase,TPasLLMImageModel.Flux3Klein,
                                                                  TPasLLMImageModel.QwenImage21])) then begin
  raise EPasLLMImage.Create('Prompt enhancement requires FLUX.3 or Qwen-Image 2.1');
 end;
 if (aRequest.OriginalFile<>'') and (not (aRequest.Model in [TPasLLMImageModel.StableDiffusion,TPasLLMImageModel.SDXL,
                                                            TPasLLMImageModel.SDXLTurbo,TPasLLMImageModel.StableDiffusionX4,
                                                            TPasLLMImageModel.SD3Medium,TPasLLMImageModel.SD35Medium,
                                                            TPasLLMImageModel.SD35Large,TPasLLMImageModel.SD35LargeTurbo])) then begin
  raise EPasLLMImage.Create('This engine does not accept a single-file Stable Diffusion checkpoint');
 end;
 if (length(aRequest.References)>0) and (not (aRequest.Model in [TPasLLMImageModel.Flux3KleinBase,TPasLLMImageModel.Flux3Klein,
                                                                TPasLLMImageModel.QwenImageLayered,TPasLLMImageModel.QwenImageEdit,
                                                                TPasLLMImageModel.QwenImageEditPlus,TPasLLMImageModel.QwenImage21])) then begin
  raise EPasLLMImage.Create('This pipeline does not accept reference images');
 end;
 if ((length(aRequest.Source.RGBA)>0) or (length(aRequest.Mask)>0)) and
    (not (aRequest.Model in [TPasLLMImageModel.StableDiffusion,TPasLLMImageModel.SDXL,TPasLLMImageModel.SDXLTurbo,
                             TPasLLMImageModel.StableDiffusionX4])) then begin
  raise EPasLLMImage.Create('This pipeline does not accept a diffusion source or mask');
 end;
 if (aRequest.RefinerDirectory<>'') and (aRequest.Model<>TPasLLMImageModel.SDXL) then begin
  raise EPasLLMImage.Create('An SDXL base checkpoint is required for a separate refiner');
 end;
 if (aRequest.RefinerOriginalFile<>'') and (aRequest.RefinerDirectory='') then begin
  raise EPasLLMImage.Create('A single-file refiner requires its configuration directory');
 end;
 if (aRequest.LoRAFile<>'') and (not (aRequest.Model in [TPasLLMImageModel.StableDiffusion,TPasLLMImageModel.SDXL,TPasLLMImageModel.SDXLTurbo])) then begin
  raise EPasLLMImage.Create('This pipeline does not accept a Stable Diffusion LoRA');
 end;
 if ((aRequest.ControlDirectory<>'') or (length(aRequest.ControlImage.RGBA)>0)) and (aRequest.Model<>TPasLLMImageModel.SD35Large) then begin
  raise EPasLLMImage.Create('SD3.5 control conditioning requires the Large model');
 end;
 if (length(aRequest.ControlPosteriorNoise)>0) and (aRequest.ControlDirectory='') then begin
  raise EPasLLMImage.Create('Control posterior noise requires a ControlNet');
 end;
 if (length(aRequest.DepthMap)>0) and (aRequest.Model<>TPasLLMImageModel.StableDiffusion) then begin
  raise EPasLLMImage.Create('A depth map requires the classic Stable Diffusion depth model');
 end;

 result:=nil;
 SetLength(result,1);
 case aRequest.Model of
  TPasLLMImageModel.ZImage,TPasLLMImageModel.ZImageTurbo:begin
   if aRequest.Model=TPasLLMImageModel.ZImage then begin
    ZImage:=TPasLLMZImageRequest.Defaults(aRequest.Directory,TPasLLMZImageVariant.Base);
   end else begin
    ZImage:=TPasLLMZImageRequest.Defaults(aRequest.Directory,TPasLLMZImageVariant.Turbo);
   end;
   ApplyOptions(ZImage.Width,ZImage.Height,ZImage.Sampling.Steps,ZImage.Sampling.Guidance);
   ZImage.Prompt:=aRequest.Prompt;
   ZImage.NegativePrompt:=aRequest.NegativePrompt;
   ZImage.InitialNoise:=aRequest.InitialNoise;
   ZImage.Seed:=aRequest.Seed;
   result[0]:=PasLLMGenerateZImage(ZImage,aExecution);
  end;
  TPasLLMImageModel.MOSSImage:begin
   MOSS:=TPasLLMMOSSImageRequest.Defaults(aRequest.Directory);
   ApplyOptions(MOSS.Width,MOSS.Height,MOSS.Steps,MOSS.Guidance);
   MOSS.Prompt:=aRequest.Prompt;
   MOSS.NegativePrompt:=aRequest.NegativePrompt;
   MOSS.InitialNoise:=aRequest.InitialNoise;
   MOSS.Seed:=aRequest.Seed;
   MOSS.Layout:=aRequest.Layout;
   result[0]:=PasLLMGenerateMOSSImage(MOSS,aExecution);
  end;
  TPasLLMImageModel.StableDiffusion,TPasLLMImageModel.SDXL,TPasLLMImageModel.SDXLTurbo,TPasLLMImageModel.StableDiffusionX4:begin
   SD:=TPasLLMStableDiffusionRequest.Defaults(aRequest.Directory,aRequest.Model in [TPasLLMImageModel.SDXL,TPasLLMImageModel.SDXLTurbo]);
   SD.OriginalFile:=aRequest.OriginalFile;
   if aRequest.Model=TPasLLMImageModel.SDXLTurbo then begin
    SD.Width:=512;
    SD.Height:=512;
    SD.Steps:=1;
    SD.Guidance:=0.0;
   end;
   if length(aRequest.Source.RGBA)>0 then begin
    aRequest.Source.Validate;
    SD.Width:=aRequest.Source.Width;
    SD.Height:=aRequest.Source.Height;
   end;
   if aRequest.Model=TPasLLMImageModel.StableDiffusionX4 then begin
    aRequest.Source.Validate;
    if (SD.Width>(high(TPasLLMInt32) div 4)) or (SD.Height>(high(TPasLLMInt32) div 4)) then begin
     raise EPasLLMImage.Create('Fourfold image dimensions exceed the supported range');
    end;
    SD.Width:=SD.Width*4;
    SD.Height:=SD.Height*4;
    SD.Guidance:=9.0;
    SD.Steps:=75;
   end;
   ApplyOptions(SD.Width,SD.Height,SD.Steps,SD.Guidance);
   SD.Prompt:=aRequest.Prompt;
   SD.NegativePrompt:=aRequest.NegativePrompt;
   SD.InitialNoise:=aRequest.InitialNoise;
   SD.Seed:=aRequest.Seed;
   SD.Source:=aRequest.Source;
   // The published denoiser binarizes at half intensity. The host also preserves the original outside those pixels.
   SetLength(SD.Mask,length(aRequest.Mask));
   for Pixel:=0 to high(SD.Mask) do begin
    if aRequest.Mask[Pixel]>=128 then begin
     SD.Mask[Pixel]:=255;
    end;
   end;
   SD.Strength:=aRequest.Strength;
   SD.RefinerDirectory:=aRequest.RefinerDirectory;
   SD.RefinerOriginalFile:=aRequest.RefinerOriginalFile;
   SD.RefinerStart:=aRequest.RefinerStart;
   SD.LoRAFile:=aRequest.LoRAFile;
   SD.LoRAStrength:=aRequest.LoRAStrength;
   SD.DepthMap:=aRequest.DepthMap;
   SD.DepthWidth:=aRequest.DepthWidth;
   SD.DepthHeight:=aRequest.DepthHeight;
   SD.UpscaleNoiseLevel:=aRequest.UpscaleNoiseLevel;
   result[0]:=PasLLMGenerateStableDiffusion(SD,aExecution);
   if length(SD.Mask)>0 then begin
    result[0]:=result[0].WithHardMask(SD.Source,SD.Mask);
   end;
  end;
  TPasLLMImageModel.SD3Medium,TPasLLMImageModel.SD35Medium,TPasLLMImageModel.SD35Large,TPasLLMImageModel.SD35LargeTurbo:begin
   SD3:=TPasLLMStableDiffusion3Request.Defaults(aRequest.Directory,aRequest.Model=TPasLLMImageModel.SD35LargeTurbo);
   SD3.OriginalFile:=aRequest.OriginalFile;
   if aRequest.Model=TPasLLMImageModel.SD35Medium then begin
    SD3.Steps:=40;
    SD3.Guidance:=4.5;
   end else if aRequest.Model=TPasLLMImageModel.SD35Large then begin
    SD3.Guidance:=3.5;
   end;
   if length(aRequest.ControlImage.RGBA)>0 then begin
    aRequest.ControlImage.Validate;
    SD3.Width:=aRequest.ControlImage.Width;
    SD3.Height:=aRequest.ControlImage.Height;
   end;
   ApplyOptions(SD3.Width,SD3.Height,SD3.Steps,SD3.Guidance);

   SD3.Prompt:=aRequest.Prompt;
   SD3.NegativePrompt:=aRequest.NegativePrompt;
   SD3.Seed:=aRequest.Seed;
   SD3.InitialNoise:=aRequest.InitialNoise;
   SD3.ControlDirectory:=aRequest.ControlDirectory;
   SD3.ControlImage:=aRequest.ControlImage;
   SD3.ControlScale:=aRequest.ControlScale;
   SD3.ControlPosteriorNoise:=aRequest.ControlPosteriorNoise;
   result[0]:=PasLLMGenerateStableDiffusion3(SD3,aExecution);
  end;
  TPasLLMImageModel.QwenImage:begin
   Width:=1024;
   Height:=1024;
   Steps:=50;
   Guidance:=4.0;
   ApplyOptions(Width,Height,Steps,Guidance);
   result[0]:=PasLLMQwenImageGenerate(aRequest.Directory,aRequest.Prompt,aRequest.NegativePrompt,Width,Height,
                                      Steps,Guidance,aRequest.Seed,aExecution,aRequest.InitialNoise);
  end;
  TPasLLMImageModel.QwenImageEdit,TPasLLMImageModel.QwenImageEditPlus:begin
   Width:=0;
   Height:=0;
   Steps:=50;
   Guidance:=4.0;
   ApplyOptions(Width,Height,Steps,Guidance);
   result[0]:=PasLLMQwenImageEdit(aRequest.Directory,aRequest.Prompt,aRequest.NegativePrompt,aRequest.References,
                                  aRequest.Model=TPasLLMImageModel.QwenImageEditPlus,Width,Height,Steps,Guidance,
                                  aRequest.Seed,aExecution,aRequest.InitialNoise);
  end;
  TPasLLMImageModel.QwenImageLayered:begin
   if (length(aRequest.References)<>1) or (aRequest.Width<>0) or (aRequest.Height<>0) then begin
    raise EPasLLMImage.Create('Qwen Image Layered requires one reference image and derives dimensions from its aspect ratio');
   end;
   Width:=0;
   Height:=0;
   Steps:=50;
   Guidance:=4.0;
   ApplyOptions(Width,Height,Steps,Guidance);
   result:=PasLLMQwenImageLayers(aRequest.Directory,aRequest.Prompt,aRequest.NegativePrompt,aRequest.References[0],
                                 aRequest.LayerCount,Steps,Guidance,aRequest.Seed,aExecution,aRequest.InitialNoise,
                                 false,aRequest.ReferenceResolution,aRequest.EnglishLayerCaption);
  end;
  TPasLLMImageModel.QwenImage21:begin
   Prompt:=aRequest.Prompt;
   Width:=2048;
   Height:=2048;
   if length(aRequest.References)>0 then begin
    Width:=0;
    Height:=0;
   end;

   if aRequest.UpsamplerDirectory<>'' then begin
    Rewrite:=PasLLMQwenImageRewrite(aRequest.UpsamplerDirectory,Prompt,aRequest.References,aRequest.Seed,aExecution);
    if Rewrite.Prompt<>'' then begin
     Prompt:=Rewrite.Prompt;
    end;
    if PasLLMQwenImageRewriteCanvas(Rewrite.Ratio,Rewrite.RatioFollow,aRequest.References,RewriteWidth,RewriteHeight) then begin
     Width:=RewriteWidth;
     Height:=RewriteHeight;
    end;
   end;

   Steps:=40;
   Guidance:=1.0;
   ApplyOptions(Width,Height,Steps,Guidance);
   result[0]:=PasLLMQwenImage21Generate(aRequest.Directory,Prompt,aRequest.NegativePrompt,Width,Height,
                                        Steps,Guidance,aRequest.Seed,aExecution,aRequest.InitialNoise,
                                        aRequest.References,aRequest.ReferenceResolution);
  end;
  TPasLLMImageModel.Flux3KleinBase,TPasLLMImageModel.Flux3Klein:begin
   if aRequest.NegativePrompt<>'' then begin
    raise EPasLLMImage.Create('FLUX.3 uses the empty string for unconditional text');
   end;
   if aRequest.Model=TPasLLMImageModel.Flux3Klein then begin
    Flux:=TPasLLMFlux3ImageRequest.Defaults(aRequest.Directory,TPasLLMFlux3ImageVariant.Klein);
   end else begin
    Flux:=TPasLLMFlux3ImageRequest.Defaults(aRequest.Directory,TPasLLMFlux3ImageVariant.KleinBase);
   end;
   ApplyOptions(Flux.Width,Flux.Height,Flux.Steps,Flux.Guidance);
   Flux.Prompt:=aRequest.Prompt;
   Flux.BoxesJSON:=aRequest.BoxesJSON;
   Flux.UpsamplerDirectory:=aRequest.UpsamplerDirectory;
   Flux.InitialNoise:=aRequest.InitialNoise;
   Flux.References:=aRequest.References;
   Flux.Seed:=aRequest.Seed;
   result[0]:=PasLLMGenerateFlux3Image(Flux,aExecution);
  end;
  else begin
   raise EPasLLMImage.Create('Unknown image model');
  end;
 end;

end;

end.
