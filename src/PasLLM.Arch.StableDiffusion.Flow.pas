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
unit PasLLM.Arch.StableDiffusion.Flow;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image;

type TPasLLMStableDiffusion3Condition=record
      Text:TPasLLMFloatDynamicArray;
      Pooled:TPasLLMFloatDynamicArray;
     end;

     TPasLLMStableDiffusion3Request=record
      Directory:string;
      OriginalFile:string;
      Prompt:TPasLLMUTF8String;
      NegativePrompt:TPasLLMUTF8String;
      MaximumTextLength:TPasLLMInt32;
      Width:TPasLLMInt32;
      Height:TPasLLMInt32;
      Seed:TPasLLMUInt64;
      Steps:TPasLLMInt32;
      Guidance:TPasLLMFloat;
      Positive:TPasLLMStableDiffusion3Condition;
      Negative:TPasLLMStableDiffusion3Condition;
      InitialNoise:TPasLLMFloatDynamicArray;
      ControlDirectory:string;
      ControlImage:TPasLLMImagePixels;
      ControlScale:TPasLLMFloat;
      // Injected HWC posterior noise follows CFG batch order: negative first when guided, then positive.
      ControlPosteriorNoise:TPasLLMFloatDynamicArray;
      class function Defaults(const aDirectory:string;const aTurbo:boolean=false):TPasLLMStableDiffusion3Request; static;
     end;

function PasLLMGenerateStableDiffusion3Prepared(const aRequest:TPasLLMStableDiffusion3Request;
                                                const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
function PasLLMGenerateStableDiffusion3(const aRequest:TPasLLMStableDiffusion3Request;
                                        const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;

implementation

uses Classes,SysUtils,Math,PasJSON,PasLLM.SafeTensors,PasLLM.Arch.StableDiffusion.Layers,PasLLM.Arch.StableDiffusion.MMDiT,
     PasLLM.Arch.StableDiffusion.VAE,PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.StableDiffusion.CLIP,PasLLM.Arch.StableDiffusion.T5;

class function TPasLLMStableDiffusion3Request.Defaults(const aDirectory:string;const aTurbo:boolean):TPasLLMStableDiffusion3Request;
begin

 result:=Default(TPasLLMStableDiffusion3Request);
 result.Directory:=aDirectory;
 result.Width:=1024;
 result.Height:=1024;
 result.Seed:=42;
 result.MaximumTextLength:=256;
 result.ControlScale:=1.0;

 if aTurbo then begin
  result.Steps:=4;
  result.Guidance:=1.0;
 end else begin
  result.Steps:=28;
  result.Guidance:=7.0;
 end;

end;

function Sigmas(const aFile:string;const aSteps,aPatches:TPasLLMInt32;out aTrain:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Stream:TFileStream;
    Root:TPasJSONItem;
    Config:TPasJSONItemObject;
    Shift,Lower,Sigma,BaseShift,MaxShift,BaseLength,MaxLength:TPasLLMDouble;
    Dynamic:boolean;
    TimeShift:string;
    Index:TPasLLMInt32;
    TrainingSteps:TPasLLMInt64;
begin

 Stream:=TFileStream.Create(aFile,fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Config:=Root as TPasJSONItemObject;
   if (TPasJSON.GetString(Config.Properties['_class_name'])<>'FlowMatchEulerDiscreteScheduler') or
      TPasJSON.GetBoolean(Config.Properties['stochastic_sampling']) or TPasJSON.GetBoolean(Config.Properties['invert_sigmas']) or
      TPasJSON.GetBoolean(Config.Properties['use_karras_sigmas']) or TPasJSON.GetBoolean(Config.Properties['use_beta_sigmas']) or
      TPasJSON.GetBoolean(Config.Properties['use_exponential_sigmas']) or
      (TPasJSON.GetNumber(Config.Properties['shift_terminal'],0.0)<>0.0) then begin
    raise EPasLLMImage.Create('Unsupported SD3 flow scheduler');
   end;

   Shift:=TPasJSON.GetNumber(Config.Properties['shift'],1.0);
   Dynamic:=TPasJSON.GetBoolean(Config.Properties['use_dynamic_shifting']);
   TrainingSteps:=TPasJSON.GetInt64(Config.Properties['num_train_timesteps'],1000);
   if (TrainingSteps<1) or (TrainingSteps>high(TPasLLMInt32)) or (Shift<=0.0) then begin
    raise EPasLLMImage.Create('Invalid SD3 flow training schedule');
   end;
   aTrain:=TrainingSteps;

   // Diffusers builds its training endpoints before applying the inference-time shift.
   if Dynamic then begin
    Lower:=1.0/aTrain;
    BaseShift:=TPasJSON.GetNumber(Config.Properties['base_shift'],0.5);
    MaxShift:=TPasJSON.GetNumber(Config.Properties['max_shift'],1.15);
    BaseLength:=TPasJSON.GetNumber(Config.Properties['base_image_seq_len'],256);
    MaxLength:=TPasJSON.GetNumber(Config.Properties['max_image_seq_len'],4096);
    if MaxLength<=BaseLength then begin
     raise EPasLLMImage.Create('Invalid SD3 dynamic shift lengths');
    end;

    Shift:=BaseShift+(((aPatches-BaseLength)*(MaxShift-BaseShift))/(MaxLength-BaseLength));
    TimeShift:=TPasJSON.GetString(Config.Properties['time_shift_type'],'exponential');
    if TimeShift='exponential' then begin
     Shift:=exp(Shift);
    end else if TimeShift<>'linear' then begin
     raise EPasLLMImage.Create('Unsupported SD3 time shift');
    end;
   end else begin
    Lower:=Shift/((aTrain+Shift)-1.0);
   end;

  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;

 result:=nil;
 SetLength(result,aSteps+1);
 for Index:=0 to aSteps-1 do begin
  Sigma:=1.0+(((Lower-1.0)*Index)/max(1,aSteps-1));
  result[Index]:=(Shift*Sigma)/(1.0+((Shift-1.0)*Sigma));
 end;
 result[aSteps]:=0.0;

end;

function PasLLMGenerateStableDiffusion3Prepared(const aRequest:TPasLLMStableDiffusion3Request;
                                                const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
var Decoder:TPasLLMStableDiffusionVAEDecoder;
    Transformer:TPasLLMStableDiffusionMMDiT;
    Control:TPasLLMStableDiffusion35ControlNet;
    Directory:string;
    Schedule,Latents,Velocity,Negative,RGB:TPasLLMFloatDynamicArray;
    Moments,Posterior,PositiveControl,NegativeControl:TPasLLMFloatDynamicArray;
    TrainingSteps,Width,Height,Index,Step,Count:TPasLLMInt32;
    Delta,Time:TPasLLMFloat;
    Seed:TPasLLMUInt64;
    Batch,Batches:TPasLLMInt32;
begin

 PasLLMImageValueCount(aRequest.Width,aRequest.Height,4,1);
 if (aRequest.Steps<1) or (aRequest.Steps>=high(TPasLLMInt32)) or IsNan(aRequest.Guidance) or
    IsInfinite(aRequest.Guidance) or (aRequest.Guidance<0.0) then begin
  raise EPasLLMImage.Create('Invalid SD3 steps or guidance');
 end;

 Directory:=IncludeTrailingPathDelimiter(aRequest.Directory);
 if (aRequest.ControlDirectory='')<>(length(aRequest.ControlImage.RGBA)=0) then begin
  raise EPasLLMImage.Create('SD3.5 requires both a ControlNet and its control image');
 end;
 if IsNan(aRequest.ControlScale) or IsInfinite(aRequest.ControlScale) then begin
  raise EPasLLMImage.Create('Invalid SD3.5 ControlNet scale');
 end;
 Seed:=aRequest.Seed;
 Control:=nil;
 Decoder:=TPasLLMStableDiffusionVAEDecoder.Create(Directory+'vae',aExecution.Pool,aExecution.Decoder,aRequest.OriginalFile);
 try
  if ((aRequest.Width mod Decoder.ScaleFactor)<>0) or ((aRequest.Height mod Decoder.ScaleFactor)<>0) then begin
   raise EPasLLMImage.Create('SD3 dimensions must be multiples of the VAE scale factor');
  end;

  Width:=aRequest.Width div Decoder.ScaleFactor;
  Height:=aRequest.Height div Decoder.ScaleFactor;
  Count:=ElementCount(Width,Height,Decoder.LatentChannels);

  if (aRequest.ControlDirectory<>'') and (aRequest.ControlScale<>0.0) then begin
   Control:=TPasLLMStableDiffusion35ControlNet.Create(aRequest.ControlDirectory,aExecution.Pool,aExecution.Denoiser);
   if (aRequest.ControlImage.Width<>aRequest.Width) or (aRequest.ControlImage.Height<>aRequest.Height) then begin
    raise EPasLLMImage.Create('SD3.5 control image dimensions differ from requested output');
   end;

   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,0,1);
   Batches:=1+ord(aRequest.Guidance>1.0);
   if (length(aRequest.ControlPosteriorNoise)>0) and (length(aRequest.ControlPosteriorNoise)<>(TPasLLMInt64(Batches)*Count)) then begin
    raise EPasLLMImage.Create('Invalid SD3.5 injected ControlNet posterior noise dimensions');
   end;

   Moments:=Decoder.EncodeImageMoments(aRequest.ControlImage);
   for Batch:=0 to Batches-1 do begin
    if length(aRequest.ControlPosteriorNoise)>0 then begin
     Posterior:=copy(aRequest.ControlPosteriorNoise,TPasLLMSizeInt(Batch)*Count,Count);
    end else begin
     SetLength(Posterior,Count);
     PasLLMFillNormalNoise(Posterior,Seed);
    end;
    if Batch=Batches-1 then begin
     PositiveControl:=Decoder.SamplePosterior(Moments,Posterior);
    end else begin
     NegativeControl:=Decoder.SamplePosterior(Moments,Posterior);
    end;
   end;
   Moments:=nil;
   Posterior:=nil;
   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.ReferenceEncoder,1,1);
  end;

  if length(aRequest.InitialNoise)>0 then begin
   if length(aRequest.InitialNoise)<>Count then begin
    raise EPasLLMImage.Create('Invalid SD3 initial noise shape');
   end;
   Latents:=copy(aRequest.InitialNoise);
  end else begin
   SetLength(Latents,Count);
   PasLLMFillNormalNoise(Latents,Seed);
  end;

  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Denoiser,0,aRequest.Steps);
  Transformer:=TPasLLMStableDiffusionMMDiT.Create(Directory+'transformer',aExecution.Pool,aExecution.Denoiser,aRequest.OriginalFile);
  try
   if (Transformer.LatentChannels<>Decoder.LatentChannels) or (Transformer.OutputChannels<>Decoder.LatentChannels) or
      ((Width mod Transformer.PatchSize)<>0) or ((Height mod Transformer.PatchSize)<>0) then begin
    raise EPasLLMImage.Create('SD3 transformer, VAE and requested dimensions disagree');
   end;

   Schedule:=Sigmas(Directory+'scheduler'+PathDelim+'scheduler_config.json',aRequest.Steps,
                    (Width div Transformer.PatchSize)*(Height div Transformer.PatchSize),TrainingSteps);
   for Step:=0 to aRequest.Steps-1 do begin

    Time:=Schedule[Step]*TrainingSteps;
    Delta:=Schedule[Step+1]-Schedule[Step];
    Velocity:=Transformer.Predict(Latents,Width,Height,Time,aRequest.Positive.Text,aRequest.Positive.Pooled,
                                  Control,PositiveControl,aRequest.ControlScale);

    if aRequest.Guidance>1.0 then begin
     Negative:=Transformer.Predict(Latents,Width,Height,Time,aRequest.Negative.Text,aRequest.Negative.Pooled,
                                   Control,NegativeControl,aRequest.ControlScale);
     for Index:=0 to Count-1 do begin
      Velocity[Index]:=Negative[Index]+(aRequest.Guidance*(Velocity[Index]-Negative[Index]));
     end;
    end;

    for Index:=0 to Count-1 do begin
     Latents[Index]:=Latents[Index]+(Delta*Velocity[Index]);
    end;
    PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Denoiser,Step+1,aRequest.Steps);

   end;
  finally
   Transformer.Free;
  end;
  FreeAndNil(Control);

  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,0,1);
  RGB:=Decoder.Decode(Latents,Width,Height);
  result:=TPasLLMImagePixels.FromDecoder(RGB,aRequest.Width,aRequest.Height);
  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,1,1);
 finally
  Control.Free;
  Decoder.Free;
 end;

end;

function PasLLMGenerateStableDiffusion3(const aRequest:TPasLLMStableDiffusion3Request;
                                        const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
const EmbeddedKeys:array[0..2] of string=
       (
        'text_encoders.clip_l.transformer.text_model.embeddings.token_embedding.weight',
        'text_encoders.clip_g.transformer.text_model.embeddings.token_embedding.weight',
        'text_encoders.t5xxl.transformer.shared.weight'
       );
      CLIPNames:array[0..1] of string=('sd3_clip_l','sd3_clip_g');
var Request:TPasLLMStableDiffusion3Request;
    Directory,Suffix:string;
    TextFiles:array[0..2] of string;
    Checkpoint:TPasLLMSafeTensorsCheckpoint;
    CLIP:TPasLLMStableDiffusionCLIP;
    T5:TPasLLMStableDiffusionT5;
    Positive,Negative:array[0..1] of TPasLLMStableDiffusionText;
    Combined:TPasLLMStableDiffusionText;
    Stage:TPasLLMInt32;
begin

 Request:=aRequest;
 Directory:=IncludeTrailingPathDelimiter(Request.Directory);
 if (Request.MaximumTextLength<1) or (Request.MaximumTextLength>512) then begin
  raise EPasLLMImage.Create('SD3 T5 text length must be between 1 and 512');
 end;

 // Single-file releases can include neither, some, or all of the three text encoders.
 if Request.OriginalFile<>'' then begin
  Checkpoint:=TPasLLMSafeTensorsCheckpoint.Create(Request.OriginalFile);
  try
   for Stage:=low(EmbeddedKeys) to high(EmbeddedKeys) do begin
    if assigned(Checkpoint.Find(EmbeddedKeys[Stage])) then begin
     TextFiles[Stage]:=Request.OriginalFile;
    end;
   end;
  finally
   Checkpoint.Free;
  end;
 end;

 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,0,3);
 for Stage:=0 to 1 do begin
  if Stage=0 then begin
   Suffix:='';
  end else begin
   Suffix:='_2';
  end;
  CLIP:=TPasLLMStableDiffusionCLIP.Create(Directory+'text_encoder'+Suffix,Directory+'tokenizer'+Suffix,
                                         aExecution.Pool,aExecution.TextEncoder,TextFiles[Stage],CLIPNames[Stage]);
  try
   Positive[Stage]:=CLIP.Encode(CLIP.Tokenize(Request.Prompt),true);
   if Request.Guidance>1.0 then begin
    Negative[Stage]:=CLIP.Encode(CLIP.Tokenize(Request.NegativePrompt),true);
   end;
  finally
   CLIP.Free;
  end;
  PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,Stage+1,3);
 end;

 // Both CLIP pools condition the global timestep. The padded CLIP tokens precede the T5 tokens.
 T5:=TPasLLMStableDiffusionT5.Create(Directory+'text_encoder_3',Directory+'tokenizer_3'+PathDelim+'tokenizer.json',
                                    aExecution.Pool,aExecution.TextEncoder,TextFiles[2]);
 try
  Combined:=PasLLMJoinCLIP(Positive[0],Positive[1],T5.Width,true);
  Request.Positive.Pooled:=Combined.Pooled;
  Request.Positive.Text:=concat(Combined.Hidden,T5.Encode(Request.Prompt,Request.MaximumTextLength));
  if Request.Guidance>1.0 then begin
   Combined:=PasLLMJoinCLIP(Negative[0],Negative[1],T5.Width,true);
   Request.Negative.Pooled:=Combined.Pooled;
   Request.Negative.Text:=concat(Combined.Hidden,T5.Encode(Request.NegativePrompt,Request.MaximumTextLength));
  end;
 finally
  T5.Free;
 end;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,3,3);

 result:=PasLLMGenerateStableDiffusion3Prepared(Request,aExecution);

end;

end.
