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
unit PasLLM.Arch.MOSSImage.Pipeline;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image,PasLLM.Arch.MOSSImage;

type TPasLLMMOSSImageRequest=record
      Directory:string;
      Prompt,NegativePrompt:TPasLLMUTF8String;
      Layout:TPasLLMMOSSLayout;
      Width,Height,Steps,NegativeSkip:TPasLLMInt32;
      Guidance,Shift:TPasLLMFloat;
      Seed:TPasLLMUInt64;
      InitialNoise:TPasLLMFloatDynamicArray;
      class function Defaults(const aDirectory:string):TPasLLMMOSSImageRequest; static;
     end;

function PasLLMGenerateMOSSImage(const aRequest:TPasLLMMOSSImageRequest;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;

implementation

uses SysUtils,Math,PasJSON,PUCU,PasLLM.Loader.Language,PasLLM.Language.Session,PasLLM.Language.Tokenizer,
     PasLLM.Arch.Language,PasLLM.Arch.ACEStep.VAE,PasLLM.Arch.ACEStep.Condition.Layers,PasLLM.Arch.ACEStep.Condition.GPU,
     PasLLM.Arch.Flux3Image.VAE;

class function TPasLLMMOSSImageRequest.Defaults(const aDirectory:string):TPasLLMMOSSImageRequest;
begin
 result:=Default(TPasLLMMOSSImageRequest);
 result.Directory:=aDirectory;
 result.Width:=1024;
 result.Height:=1024;
 result.Steps:=50;
 result.NegativeSkip:=22;
 result.Guidance:=3.0;
 result.Shift:=5.0;
 result.Seed:=42;
end;

function PasLLMGenerateMOSSImage(const aRequest:TPasLLMMOSSImageRequest;const aExecution:TPasLLMImageExecution):TPasLLMImagePixels;
var Path:string;
    Prompt:TPasLLMUTF8String;
    Source:TPasLLMLanguageFile;
    Session:TPasLLMLanguageSession;
    Tokenizer:TPasLLMLanguageTokenizer;
    Config:TPasJSONItemObject;
    PositiveIDs,NegativeIDs:TPasLLMInt32DynamicArray;
    TextWidth,TokenCount,Width,Height:TPasLLMInt32;
    Count:TPasLLMSizeInt;
    Seed:TPasLLMUInt64;
    Positive,Negative:TPasLLMMOSSCondition;
    Layers:TPasLLMCondLayers;
    Model:TPasLLMMOSSImage;
    Decoder:TPasLLMFlux3VAEDecoder;
    Latents,RGB:TPasLLMFloatDynamicArray;

 function PromptIDs(const aPrompt:TPasLLMUTF8String):TPasLLMInt32DynamicArray;
 begin

  // The publisher's one-message template opens the assistant thinking channel for conditioning.
  result:=Tokenizer.Encode('<|im_start|>user'+#10+PUCUUTF8Trim(aPrompt)+'<|im_end|>'+#10+'<|im_start|>assistant'+#10+'<think>'+#10);
  if length(result)>4096 then begin
   SetLength(result,4096);
  end;

 end;

 function Encode(const aTokens:TPasLLMInt32DynamicArray;const aOffset:TPasLLMInt32):TPasLLMMOSSCondition;
 var Index:TPasLLMInt32;
     Hidden:TPasLLMFloatDynamicArray;
 begin

  Session.Reset;
  result:=Default(TPasLLMMOSSCondition);
  SetLength(result.Values,CondCount(length(aTokens),TextWidth));
  for Index:=0 to high(aTokens) do begin
   Session.Token(aTokens[Index]);
   Hidden:=Session.Hidden;
   Move(Hidden[0],result.Values[TPasLLMSizeInt(Index)*TextWidth],TextWidth*SizeOf(TPasLLMFloat));
   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,aOffset+Index+1,TokenCount);
  end;

 end;

begin

 Path:=IncludeTrailingPathDelimiter(aRequest.Directory);
 PasLLMImageValueCount(aRequest.Width,aRequest.Height,4,1);
 if ((aRequest.Width mod 16)<>0) or ((aRequest.Height mod 16)<>0) or (aRequest.Steps<=0) or
    IsNan(aRequest.Guidance) or IsInfinite(aRequest.Guidance) or (aRequest.Guidance<0) or
    IsNan(aRequest.Shift) or IsInfinite(aRequest.Shift) or (aRequest.Shift<=0) then begin
  raise EPasLLMImage.Create('Invalid MOSS-Image dimensions or sampling settings');
 end;
 Width:=aRequest.Width div 16;
 Height:=aRequest.Height div 16;
 Count:=PasLLMImageValueCount(Width,Height,128,SizeOf(TPasLLMFloat));
 if assigned(aRequest.InitialNoise) and (length(aRequest.InitialNoise)<>Count) then begin
  raise EPasLLMImage.Create('MOSS-Image initial noise must be a packed HWC latent grid');
 end;
 if length(aRequest.Layout.Items)>0 then begin
  if (aRequest.Prompt<>'') or (aRequest.Layout.Width<>aRequest.Width) or (aRequest.Layout.Height<>aRequest.Height) then begin
   raise EPasLLMImage.Create('Use one MOSS layout matching the image size or a free prompt');
  end;
  Prompt:=aRequest.Layout.Prompt;
 end else begin
  Prompt:=aRequest.Prompt;
 end;

 Source:=TPasLLMLanguageFile.Open(Path+'text_encoder');
 try
  if (not assigned(Source)) or (Source.Architecture<>'qwen3_5') then begin
   raise EPasLLMImage.Create('Expected a Qwen3.5 text encoder for MOSS-Image');
  end;
  Config:=Source.Config.Properties['text_config'] as TPasJSONItemObject;
  if not assigned(Config) then begin
   raise EPasLLMImage.Create('Missing MOSS-Image text encoder configuration');
  end;
  TextWidth:=TPasJSON.GetInt64(Config.Properties['hidden_size']);
  Tokenizer:=TPasLLMLanguageTokenizer.CreateQwen3(Path+'tokenizer'+PathDelim+'tokenizer.json',TPasJSON.GetInt64(Config.Properties['vocab_size']));
  try
   PositiveIDs:=PromptIDs(Prompt);
   NegativeIDs:=nil;
   if aRequest.Guidance<>1.0 then begin
    NegativeIDs:=PromptIDs(aRequest.NegativePrompt);
   end;
   TokenCount:=length(PositiveIDs)+length(NegativeIDs);
   PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.TextEncoder,0,TokenCount);

   Session:=TPasLLMLanguageSession.Create(Source,TextWidth,4096);
   try
    Session.Weights.SetDevice(aExecution.TextEncoder,aExecution.Pool);
    Session.Weights.SetPlacement(TPasLLMLanguagePlacement.Layers,TPasJSON.GetInt64(Config.Properties['num_hidden_layers']),-1,0,-1);
    if assigned(aExecution.TextEncoder) then begin
     Session.Weights.EnableMappedBF16;
    end;
    Positive:=Encode(PositiveIDs,0);
    if length(NegativeIDs)>0 then begin
     Negative:=Encode(NegativeIDs,length(PositiveIDs));
    end else begin
     Negative:=Default(TPasLLMMOSSCondition);
    end;
   finally
    FreeAndNil(Session);
   end;
  finally
   FreeAndNil(Tokenizer);
  end;
 finally
  FreeAndNil(Source);
 end;

 if assigned(aRequest.InitialNoise) then begin
  Latents:=aRequest.InitialNoise;
 end else begin
  SetLength(Latents,Count);
  Seed:=aRequest.Seed;
  PasLLMFillNormalNoise(Latents,Seed);
 end;

 if assigned(aExecution.Denoiser) then begin
  Layers:=TPasLLMCondLayersGPU.Create(aExecution.Denoiser,aExecution.Pool);
 end else begin
  Layers:=TPasLLMCondLayers.Create(aExecution.Pool);
 end;
 try
  Model:=TPasLLMMOSSImage.Create(Path+'transformer',Layers);
  try
   Latents:=Model.Denoise(Latents,Positive,Negative,Width,Height,aRequest.Steps,aRequest.Guidance,
                         aRequest.Shift,aRequest.NegativeSkip,aExecution.Progress);
  finally
   FreeAndNil(Model);
  end;
 finally
  FreeAndNil(Layers);
 end;

 Positive.Values:=nil;
 Negative.Values:=nil;
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,0,1);
 Decoder:=TPasLLMFlux3VAEDecoder.CreateDiffusers(Path+'vae',aExecution.Pool,aExecution.Decoder);
 try
  RGB:=Decoder.Decode(Latents,Width,Height);
 finally
  FreeAndNil(Decoder);
 end;
 result:=TPasLLMImagePixels.FromDecoder(RGB,aRequest.Width,aRequest.Height);
 PasLLMImageReport(aExecution.Progress,TPasLLMImageStage.Decoder,1,1);

end;

end.
