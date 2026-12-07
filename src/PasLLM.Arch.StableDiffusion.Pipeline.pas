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
unit PasLLM.Arch.StableDiffusion.Pipeline;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image;

type TPasLLMStableDiffusionRequest=record
      Directory:string;
      OriginalFile:string;
      Prompt:TPasLLMUTF8String;
      NegativePrompt:TPasLLMUTF8String;
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
      Seed:TPasLLMUInt64;
      Steps:TPasLLMInt32;
      Guidance:TPasLLMFloat;
      InitialNoise:TPasLLMFloatDynamicArray;
      Source:TPasLLMImagePixels;
      Mask:TPasLLMUInt8DynamicArray;
      Strength:TPasLLMFloat;
      AestheticScore:TPasLLMFloat;
      NegativeAestheticScore:TPasLLMFloat;
      PosteriorNoise:TPasLLMFloatDynamicArray;
      MaskedPosteriorNoise:TPasLLMFloatDynamicArray;
      RefinerDirectory:string;
      RefinerOriginalFile:string;
      RefinerStart:TPasLLMFloat;
      LoRAFile:string;
      LoRAStrength:TPasLLMFloat;
      DepthMap:TPasLLMFloatDynamicArray;
      DepthWidth,DepthHeight:TPasLLMInt32;
      UpscaleNoiseLevel:TPasLLMInt32;
      LowResolutionNoise:TPasLLMFloatDynamicArray;
      class function Defaults(const aDirectory:string;const aXL:boolean=true):TPasLLMStableDiffusionRequest; static;
     end;

function PasLLMGenerateStableDiffusion(const aRequest:TPasLLMStableDiffusionRequest;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.Arch.StableDiffusion.UNet,PasLLM.Arch.StableDiffusion.VAE,
     PasLLM.Arch.StableDiffusion.CLIP,PasLLM.Arch.StableDiffusion.Euler,PasLLM.Arch.StableDiffusion.Discrete,
     PasLLM.Arch.StableDiffusion.LoRA,PasLLM.Arch.StableDiffusion.Depth,PasLLM.Arch.ACEStep.VAE;

class function TPasLLMStableDiffusionRequest.Defaults(const aDirectory:string;const aXL:boolean):TPasLLMStableDiffusionRequest;
var Model,FileName:string;
    Root:TPasJSONItem;
    Blocks:TPasJSONItemArray;
    Grid,Scale:TPasLLMInt64;

 function ReadConfig(const aFile:string):TPasJSONItem;
 var Stream:TFileStream;
 begin
  Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);
  try
   result:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  finally
   Stream.Free;
  end;
 end;

begin

 result:=Default(TPasLLMStableDiffusionRequest);
 result.Directory:=aDirectory;
 result.Seed:=42;
 result.Steps:=50;
 result.UpscaleNoiseLevel:=20;
 result.Strength:=0.8;
 result.AestheticScore:=6.0;
 result.NegativeAestheticScore:=2.5;
 result.RefinerStart:=0.8;
 result.LoRAStrength:=1.0;
 if aXL then begin
  result.Width:=1024;
  result.Height:=1024;
  result.Guidance:=5.0;
 end else begin
  result.Width:=512;
  result.Height:=512;
  result.Guidance:=7.5;
 end;

 Model:=IncludeTrailingPathDelimiter(aDirectory);
 FileName:=Model+'unet'+PathDelim+'config.json';
 if (aDirectory<>'') and FileExists(FileName) and FileExists(Model+'vae'+PathDelim+'config.json') then begin
  Root:=ReadConfig(FileName);
  try
   Grid:=TPasJSON.GetInt64((Root as TPasJSONItemObject).Properties['sample_size'],0);
  finally
   Root.Free;
  end;
  Root:=ReadConfig(Model+'vae'+PathDelim+'config.json');
  try
   Blocks:=(Root as TPasJSONItemObject).Properties['block_out_channels'] as TPasJSONItemArray;
   if assigned(Blocks) and (Blocks.Count>0) and (Blocks.Count<=16) then begin
    Scale:=1 shl (Blocks.Count-1);
    if (Grid>0) and (Grid<=(high(TPasLLMInt32) div Scale)) then begin
     result.Width:=Grid*Scale;
     result.Height:=result.Width;
    end;
   end;
  finally
   Root.Free;
  end;
 end;

end;

function Gaussian(const aInjected:TPasLLMFloatDynamicArray;const aCount:TPasLLMSizeInt;
                  var aState:TPasLLMUInt64):TPasLLMFloatDynamicArray;
begin

 result:=aInjected;
 if length(result)=0 then begin
  SetLength(result,aCount);
  PasLLMFillNormalNoise(result,aState);
 end else if length(result)<>aCount then begin
  raise EPasLLMImage.Create('Injected Gaussian noise shape differs from HWC latents');
 end;

end;

function LatentMask(const aRequest:TPasLLMStableDiffusionRequest;const aWidth,aHeight,aScale:TPasLLMInt32):TPasLLMUInt8DynamicArray;
var X,Y:TPasLLMInt32;
begin

 result:=nil;
 SetLength(result,PasLLMImageValueCount(aWidth,aHeight,1,1));
 for Y:=0 to aHeight-1 do begin
  for X:=0 to aWidth-1 do begin
   result[(Y*aWidth)+X]:=ord(aRequest.Mask[((Y*aScale)*aRequest.Width)+(X*aScale)]>=128);
  end;
 end;

end;

// Torch's non-antialiased bicubic interpolation uses Keys' kernel with a=-0.75 and replicated boundary samples.
function PrepareDepth(const aMap:TPasLLMFloatDynamicArray;const aMapWidth,aMapHeight,aWidth,aHeight:TPasLLMInt32):TPasLLMFloatDynamicArray;
var X,Y,BaseX,BaseY,DX,DY,IX,IY,Index:TPasLLMInt32;
    SX,SY,Total,Row,Minimum,Maximum:TPasLLMDouble;

 function Cubic(const aOffset:TPasLLMDouble):TPasLLMDouble;
 var D:TPasLLMDouble;
 begin
  D:=abs(aOffset);
  if D<=1.0 then begin
   result:=(((1.25*D)-2.25)*D*D)+1.0;
  end else if D<2.0 then begin
   result:=(((-0.75*D+3.75)*D-6.0)*D)+3.0;
  end else begin
   result:=0.0;
  end;
 end;

begin

 result:=nil;
 if length(aMap)<>PasLLMImageValueCount(aMapWidth,aMapHeight,1,SizeOf(TPasLLMFloat)) then begin
  raise EPasLLMImage.Create('SD2 depth map dimensions disagree');
 end;
 SetLength(result,PasLLMImageValueCount(aWidth,aHeight,1,SizeOf(TPasLLMFloat)));
 Minimum:=Infinity;
 Maximum:=-Infinity;

 for Y:=0 to aHeight-1 do begin
  SY:=((Y+0.5)*aMapHeight/aHeight)-0.5;
  BaseY:=floor(SY);
  for X:=0 to aWidth-1 do begin
   SX:=((X+0.5)*aMapWidth/aWidth)-0.5;
   BaseX:=floor(SX);
   Total:=0.0;
   for DY:=-1 to 2 do begin
    IY:=min(aMapHeight-1,max(0,BaseY+DY));
    Row:=0.0;
    for DX:=-1 to 2 do begin
     IX:=min(aMapWidth-1,max(0,BaseX+DX));
     Row:=Row+(Cubic(SX-(BaseX+DX))*aMap[(IY*aMapWidth)+IX]);
    end;
    Total:=Total+(Cubic(SY-(BaseY+DY))*Row);
   end;
   if IsNan(Total) or IsInfinite(Total) then begin
    raise EPasLLMImage.Create('SD2 depth map contains a nonfinite value');
   end;
   result[(Y*aWidth)+X]:=Total;
   Minimum:=min(Minimum,Total);
   Maximum:=max(Maximum,Total);
  end;
 end;

 if Maximum<=Minimum then begin
  raise EPasLLMImage.Create('SD2 depth map has no depth variation');
 end;
 for Index:=0 to high(result) do begin
  result[Index]:=((2.0*(result[Index]-Minimum))/(Maximum-Minimum))-1.0;
 end;

end;

function ConditionedInput(const aInput,aMasked,aMap:TPasLLMFloatDynamicArray;
                      const aChannels:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Row,Offset,Width,Pixels,MapChannels:TPasLLMSizeInt;
begin

 result:=nil;
 Pixels:=length(aInput) div aChannels;
 MapChannels:=length(aMap) div Pixels;
 Width:=aChannels+MapChannels;
 if length(aMasked)>0 then begin
  inc(Width,aChannels);
 end;
 SetLength(result,PasLLMImageValueCount(Pixels,1,Width,SizeOf(TPasLLMFloat)));
 for Row:=0 to Pixels-1 do begin
  Offset:=Row*Width;
  Move(aInput[Row*aChannels],result[Offset],aChannels*SizeOf(TPasLLMFloat));
  Move(aMap[Row*MapChannels],result[Offset+aChannels],MapChannels*SizeOf(TPasLLMFloat));
  if length(aMasked)>0 then begin
   Move(aMasked[Row*aChannels],result[Offset+aChannels+MapChannels],aChannels*SizeOf(TPasLLMFloat));
  end;
 end;

end;

function GenerateStage(const aRequest:TPasLLMStableDiffusionRequest;const aExecution:TPasLLMImageExecution;
                       const aDirectory:string;const aRefining:boolean;var aHandoff:TPasLLMFloatDynamicArray;
                       var aState:TPasLLMUInt64;const aLoRA:TPasLLMStableDiffusionLoRA):TPasLLMImagePixels;
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Directory,Name,Suffix,OriginalFile:string;
    Encoder:TPasLLMStableDiffusionCLIP;
    UNet:TPasLLMStableDiffusionUNet;
    Decoder:TPasLLMStableDiffusionVAEDecoder;
    Estimator:TPasLLMStableDiffusionDepthEstimator;
    Schedule,LowResolution:TPasLLMStableDiffusionEuler;
    Positive,Negative,Part:TPasLLMStableDiffusionText;
    Latents,Input,Prediction,Unconditional,IDs,NegativeIDs,RGB,StepNoise:TPasLLMFloatDynamicArray;
    Clean,Masked,Noise:TPasLLMFloatDynamicArray;
    Mask:TPasLLMUInt8DynamicArray;
    ChannelMap,DepthMap:TPasLLMFloatDynamicArray;
    DepthWidth,DepthHeight:TPasLLMInt32;
    Stage,Step,Width,Height,Total,First,Last,Cutoff,NoiseClass:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Count:TPasLLMSizeInt;
    CleanScale,NoiseScale:TPasLLMFloat;
    XL,Guided,Zeros,Aesthetics,SingleEncoder,WithSource,WithMask,ExtraChannels,Depth,Upscale:boolean;
begin

 result:=Default(TPasLLMImagePixels);
 PasLLMImageValueCount(aRequest.Width,aRequest.Height,4,1);
 if (aRequest.Steps<=0) or IsNan(aRequest.Guidance) or IsInfinite(aRequest.Guidance) or (aRequest.Guidance<0) then begin
  raise EPasLLMImage.Create('Invalid diffusion steps or guidance');
 end;

 // A chained refiner consumes the base's latent handoff directly, including any earlier masked edit.
 WithSource:=(not aRefining) and ((length(aRequest.Source.RGBA)>0) or (aRequest.Source.Width<>0) or (aRequest.Source.Height<>0));
 WithMask:=(not aRefining) and (length(aRequest.Mask)>0);
 if WithSource then begin
  aRequest.Source.Validate;
  if IsNan(aRequest.Strength) or (aRequest.Strength<=0.0) or (aRequest.Strength>1.0) then begin
   raise EPasLLMImage.Create('Image strength must be positive and at most one');
  end;
 end;
 if WithMask and ((not WithSource) or (length(aRequest.Mask)<>PasLLMImageValueCount(aRequest.Width,aRequest.Height,1,1))) then begin
  raise EPasLLMImage.Create('Inpainting requires one grayscale mask value per source pixel');
 end;

 Directory:=IncludeTrailingPathDelimiter(aDirectory);
 if aRefining then begin
  OriginalFile:=aRequest.RefinerOriginalFile;
 end else begin
  OriginalFile:=aRequest.OriginalFile;
 end;
 Stream:=TFileStream.Create(Directory+'model_index.json',fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   Name:=TPasJSON.GetString(Config.Properties['_class_name']);
   XL:=(Name='StableDiffusionXLPipeline') or (Name='StableDiffusionXLImg2ImgPipeline') or (Name='StableDiffusionXLInpaintPipeline');
   Depth:=Name='StableDiffusionDepth2ImgPipeline';
   Upscale:=Name='StableDiffusionUpscalePipeline';
   NoiseClass:=-1;
   if Upscale then begin
    NoiseClass:=aRequest.UpscaleNoiseLevel;
    if (NoiseClass<0) or (NoiseClass>TPasJSON.GetInt64(Config.Properties['max_noise_level'],350)) then begin
     raise EPasLLMImage.Create('Noise level exceeds the upscaler training range');
    end;
   end;
   if (not XL) and (not Depth) and (not Upscale) and (Name<>'StableDiffusionPipeline') and (Name<>'StableDiffusionImg2ImgPipeline') and
      (Name<>'StableDiffusionInpaintPipeline') then begin
    raise EPasLLMImage.Create('Expected a Stable Diffusion pipeline');
   end;
   SingleEncoder:=XL and (Config.Properties['text_encoder'] is TPasJSONItemArray) and
                  (TPasJSONItemArray(Config.Properties['text_encoder']).Count=2) and
                  (TPasJSONItemArray(Config.Properties['text_encoder']).Items[1] is TPasJSONItemNull);
   Aesthetics:=TPasJSON.GetBoolean(Config.Properties['requires_aesthetics_score'],false);
   Zeros:=XL and (aRequest.NegativePrompt='') and TPasJSON.GetBoolean(Config.Properties['force_zeros_for_empty_prompt'],true);
  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;

 if Upscale then begin
  if (not WithSource) or WithMask or (TPasLLMInt64(aRequest.Source.Width)*4<>aRequest.Width) or
     (TPasLLMInt64(aRequest.Source.Height)*4<>aRequest.Height) then begin
   raise EPasLLMImage.Create('SD upscaler requires an RGB source at one quarter of each output dimension');
  end;
  // The upscaler conditions all steps on the noised RGB data and starts directly from Gaussian latents.
  WithSource:=false;
 end else if WithSource and ((aRequest.Source.Width<>aRequest.Width) or (aRequest.Source.Height<>aRequest.Height)) then begin
  raise EPasLLMImage.Create('Source image and target dimensions must match');
 end;
 if ((not Depth) and (length(aRequest.DepthMap)>0)) or (Depth and ((not WithSource) or WithMask)) then begin
  raise EPasLLMImage.Create('SD2 depth conditioning requires a depth-to-image checkpoint and an unmasked source');
 end;
 if (aRequest.RefinerDirectory<>'') and (not XL) then begin
  raise EPasLLMImage.Create('SDXL base and refiner must both be XL pipelines');
 end;
 if Aesthetics and (not WithSource) and (not aRefining) then begin
  raise EPasLLMImage.Create('SDXL refiner requires a source image or base latent handoff');
 end;

 // Keep SDXL's two token streams independent through their respective CLIP encoders.
 Guided:=aRequest.Guidance>1.0;
 Total:=1+ord(XL and (not SingleEncoder));
 Positive:=Default(TPasLLMStableDiffusionText);
 Negative:=Default(TPasLLMStableDiffusionText);
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,0,Total);

 for Stage:=1 to Total do begin

  if (Stage=2) or SingleEncoder then begin
   Suffix:='_2';
  end else begin
   Suffix:='';
  end;

  Encoder:=TPasLLMStableDiffusionCLIP.Create(Directory+'text_encoder'+Suffix,Directory+'tokenizer'+Suffix,
                                            aExecution.Pool,aExecution.TextEncoder,OriginalFile,'text_encoder'+Suffix);
  try
   Encoder.UseLoRA(aLoRA,'text_encoder'+Suffix);
   Part:=Encoder.Encode(Encoder.Tokenize(aRequest.Prompt),XL);
   if Stage=1 then begin
    Positive:=Part;
   end else begin
    Positive:=PasLLMJoinCLIP(Positive,Part);
   end;

   if Guided and (not Zeros) then begin
    Part:=Encoder.Encode(Encoder.Tokenize(aRequest.NegativePrompt),XL);
    if Stage=1 then begin
     Negative:=Part;
    end else begin
     Negative:=PasLLMJoinCLIP(Negative,Part);
    end;
   end;
  finally
   Encoder.Free;
  end;

  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,Stage,Total);

 end;
 Part:=Default(TPasLLMStableDiffusionText);

 if Guided and Zeros then begin
  SetLength(Negative.Hidden,length(Positive.Hidden));
  SetLength(Negative.Pooled,length(Positive.Pooled));
 end;

 // Euler uses the checkpoint's training betas and prediction type on every supported pipeline.
 Schedule:=nil;
 UNet:=nil;
 Decoder:=TPasLLMStableDiffusionVAEDecoder.Create(Directory+'vae',aExecution.Pool,aExecution.Decoder,OriginalFile);
 try
  if ((aRequest.Width mod Decoder.ScaleFactor)<>0) or ((aRequest.Height mod Decoder.ScaleFactor)<>0) then begin
   raise EPasLLMImage.Create('Image size must be divisible by the VAE scale factor');
  end;

  Width:=aRequest.Width div Decoder.ScaleFactor;
  Height:=aRequest.Height div Decoder.ScaleFactor;
  Count:=PasLLMImageValueCount(Width,Height,Decoder.LatentChannels,SizeOf(TPasLLMFloat));
  Schedule:=PasLLMOpenStableDiffusionSchedule(Directory+'scheduler'+PathDelim+'scheduler_config.json',aRequest.Steps,
                                             Depth or WithMask or Upscale,WithMask);

  UNet:=TPasLLMStableDiffusionUNet.Create(Directory+'unet',aExecution.Pool,aExecution.Denoiser,OriginalFile);
  UNet.UseLoRA(aLoRA,'unet',UNet.LayersPerBlock);
  ExtraChannels:=WithMask and (UNet.InputChannels=(2*Decoder.LatentChannels)+1);
  if (UNet.XL<>XL) or ((UNet.InputChannels<>Decoder.LatentChannels+ord(Depth)+(3*ord(Upscale))) and (not ExtraChannels)) or (UNet.OutputChannels<>Decoder.LatentChannels) or
     (UNet.TextWidth<>Positive.Width) then begin
   raise EPasLLMImage.Create('Diffusion pipeline component dimensions disagree');
  end;

  // Image strength selects a suffix of the trajectory. The refiner's boundary is measured in training timesteps.
  First:=0;
  Last:=Schedule.StepCount;
  if WithSource and (not aRefining) then begin
   First:=aRequest.Steps-trunc(aRequest.Steps*TPasLLMDouble(aRequest.Strength));
  end;
  if aRequest.RefinerDirectory<>'' then begin
   Cutoff:=round(Schedule.TrainingSteps*(1.0-aRequest.RefinerStart));
   Step:=0;
   while (Step<Last) and (Schedule.Timesteps[Step]>=Cutoff) do begin
    inc(Step);
   end;
   if aRefining then begin
    First:=Step;
   end else begin
    Last:=Step;
   end;
  end;
  if First>=Last then begin
   raise EPasLLMImage.Create('Image strength or refiner boundary leaves no denoising steps');
  end;

  if WithMask then begin
   Mask:=LatentMask(aRequest,Width,Height,Decoder.ScaleFactor);
   if ExtraChannels then begin
    SetLength(ChannelMap,length(Mask));
    for Index:=0 to high(Mask) do begin
     ChannelMap[Index]:=Mask[Index];
    end;
   end;
  end else if Depth then begin
   DepthMap:=aRequest.DepthMap;
   DepthWidth:=aRequest.DepthWidth;
   DepthHeight:=aRequest.DepthHeight;
   if length(DepthMap)=0 then begin
    Estimator:=TPasLLMStableDiffusionDepthEstimator.Create(Directory,aExecution.Pool,aExecution.Denoiser);
    try
     DepthMap:=Estimator.Estimate(aRequest.Source,DepthWidth,DepthHeight);
    finally
     Estimator.Free;
    end;
   end;
   ChannelMap:=PrepareDepth(DepthMap,DepthWidth,DepthHeight,Width,Height);
  end else if Upscale then begin
   if Decoder.ScaleFactor<>4 then begin
    raise EPasLLMImage.Create('The Stable Diffusion upscaler requires a fourfold VAE decoder');
   end;
   LowResolution:=TPasLLMStableDiffusionEuler.Create(Directory+'low_res_scheduler'+PathDelim+'scheduler_config.json',1,true);
   try
    LowResolution.TrainingNoiseFactors(NoiseClass,CleanScale,NoiseScale);
   finally
    LowResolution.Free;
   end;
   ChannelMap:=copy(Gaussian(aRequest.LowResolutionNoise,PasLLMImageValueCount(Width,Height,3,SizeOf(TPasLLMFloat)),aState));
   for Index:=0 to high(ChannelMap) do begin
    ChannelMap[Index]:=(((aRequest.Source.RGBA[((Index div 3)*4)+(Index mod 3)]/255.0)*2.0)-1.0)*CleanScale+
                        (ChannelMap[Index]*NoiseScale);
   end;
  end;
  if WithSource then begin
   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,0,1);
   if (not ExtraChannels) or (aRequest.Strength<1.0) then begin
    Clean:=Decoder.SamplePosterior(Decoder.EncodeImageMoments(aRequest.Source),Gaussian(aRequest.PosteriorNoise,Count,aState));
   end;
  end;

  if not aRefining then begin
   Noise:=Gaussian(aRequest.InitialNoise,Count,aState);
  end;
  if ExtraChannels then begin
   Masked:=Decoder.SamplePosterior(Decoder.EncodeImageMoments(aRequest.Source,aRequest.Mask),Gaussian(aRequest.MaskedPosteriorNoise,Count,aState));
  end;
  if WithSource then begin
   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,1,1);
  end;

  if aRefining then begin
   if length(aHandoff)<>Count then begin
    raise EPasLLMImage.Create('Base and refiner latent dimensions disagree');
   end;
   Latents:=aHandoff;
   aHandoff:=nil;
  end else begin
   SetLength(Latents,Count);
   if WithSource and ((not WithMask) or (aRequest.Strength<1.0)) then begin
    Schedule.NoiseFactors(First,CleanScale,NoiseScale);
    for Index:=0 to Count-1 do begin
     Latents[Index]:=(Clean[Index]*CleanScale)+(Noise[Index]*NoiseScale);
    end;
   end else begin
    for Index:=0 to Count-1 do begin
     Latents[Index]:=Noise[Index]*Schedule.InitialSigma;
    end;
   end;
  end;

  if Aesthetics then begin
   IDs:=[aRequest.Height,aRequest.Width,0.0,0.0,aRequest.AestheticScore];
   NegativeIDs:=[aRequest.Height,aRequest.Width,0.0,0.0,aRequest.NegativeAestheticScore];
  end else if XL then begin
   IDs:=[aRequest.Height,aRequest.Width,0.0,0.0,aRequest.Height,aRequest.Width];
   NegativeIDs:=IDs;
  end else begin
   IDs:=nil;
   NegativeIDs:=nil;
  end;

  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Denoiser,0,Last-First);
  for Step:=First to Last-1 do begin

   Input:=Schedule.ScaleInput(Latents,Step);
   if length(ChannelMap)>0 then begin
    Input:=ConditionedInput(Input,Masked,ChannelMap,Decoder.LatentChannels);
   end;

   Prediction:=UNet.Predict(Input,Width,Height,Schedule.Timesteps[Step],Positive.Hidden,Positive.Pooled,IDs,NoiseClass);
   if Guided then begin
    Unconditional:=UNet.Predict(Input,Width,Height,Schedule.Timesteps[Step],Negative.Hidden,Negative.Pooled,NegativeIDs,NoiseClass);
    for Index:=0 to high(Prediction) do begin
     Prediction[Index]:=Unconditional[Index]+(aRequest.Guidance*(Prediction[Index]-Unconditional[Index]));
    end;
   end;

   if Schedule.Ancestral and ((Step+1)<Schedule.StepCount) then begin
    SetLength(StepNoise,Count);
    PasLLMFillNormalNoise(StepNoise,aState);
   end;
   Schedule.Advance(Latents,Prediction,Step,StepNoise);
   if WithMask and (not ExtraChannels) then begin
    CleanScale:=1.0;
    NoiseScale:=0.0;
    if Step+1<Last then begin
     Schedule.NoiseFactors(Step+1,CleanScale,NoiseScale);
    end;
    for Index:=0 to Count-1 do begin
     if Mask[Index div Decoder.LatentChannels]=0 then begin
      Latents[Index]:=(Clean[Index]*CleanScale)+(Noise[Index]*NoiseScale);
     end;
    end;
   end;

   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Denoiser,Step-First+1,Last-First);

  end;

  FreeAndNil(UNet);
  if (aRequest.RefinerDirectory<>'') and (not aRefining) then begin
   aHandoff:=Latents;
   exit;
  end;

  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,0,1);
  RGB:=Decoder.Decode(Latents,Width,Height);
  result:=TPasLLMImagePixels.FromDecoder(RGB,aRequest.Width,aRequest.Height);
  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,1,1);
 finally
  UNet.Free;
  Schedule.Free;
  Decoder.Free;
 end;

end;

function PasLLMGenerateStableDiffusion(const aRequest:TPasLLMStableDiffusionRequest;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
var Handoff:TPasLLMFloatDynamicArray;
    State:TPasLLMUInt64;
    Adapter:TPasLLMStableDiffusionLoRA;
begin

 if (aRequest.RefinerOriginalFile<>'') and (aRequest.RefinerDirectory='') then begin
  raise EPasLLMImage.Create('Original refiner weights need a refiner configuration directory');
 end;
 if (aRequest.RefinerDirectory<>'') and
    (IsNan(aRequest.RefinerStart) or (aRequest.RefinerStart<=0.0) or (aRequest.RefinerStart>=1.0)) then begin
  raise EPasLLMImage.Create('Refiner boundary must be strictly between zero and one');
 end;

 State:=aRequest.Seed;
 Handoff:=nil;
 Adapter:=nil;
 try
  if aRequest.LoRAFile<>'' then begin
   Adapter:=TPasLLMStableDiffusionLoRA.Create(aRequest.LoRAFile,aRequest.LoRAStrength);
  end;
  result:=GenerateStage(aRequest,aExecution,aRequest.Directory,false,Handoff,State,Adapter);
  if assigned(Adapter) then begin
   Adapter.CheckTargets;
  end;
 finally
  Adapter.Free;
 end;

 if aRequest.RefinerDirectory<>'' then begin
  result:=GenerateStage(aRequest,aExecution,aRequest.RefinerDirectory,true,Handoff,State,nil);
 end;

end;

end.
