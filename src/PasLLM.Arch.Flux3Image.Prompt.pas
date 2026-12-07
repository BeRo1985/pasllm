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
unit PasLLM.Arch.Flux3Image.Prompt;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image,PasLLM.Arch.Language;

function Flux3PreparePromptReference(const aImage:TPasLLMImagePixels;const aCount:TPasLLMInt32):TPasLLMLanguageImage;
function Flux3ExpandPrompt(const aDirectory:string;const aPrompt:TPasLLMUTF8String;const aImages:TPasLLMImageLayers;
                           const aExecution:TPasLLMImageExecution;const aExplicitBoxes:boolean=false):TPasLLMUTF8String;

implementation

uses Classes,SysUtils,Math,PasJSON,PUCU,PinjaChatTemplate,PasLLM.ChatTemplate,PasLLM.Loader.Language,
     PasLLM.Image.Prompt,PasLLM.Image.Resize,PasLLM.Image.JPEG,PasLLM.Arch.Flux3Image.Layout;

function Flux3PreparePromptReference(const aImage:TPasLLMImagePixels;const aCount:TPasLLMInt32):TPasLLMLanguageImage;
var Width,Height,Limit,Channel,DecodedWidth,DecodedHeight:TPasLLMInt32;
    Index:TPasLLMSizeInt;
    Alpha:TPasLLMInt32;
    Scale:TPasLLMDouble;
    RGB:TPasLLMImagePixels;
    Encoded,Decoded:TPasLLMUInt8DynamicArray;
begin

 aImage.Validate;
 if (aCount<1) or (aCount>10) or (max(aImage.Width,aImage.Height)/min(aImage.Width,aImage.Height)>200.0) then begin
  raise EPasLLMImage.Create('Invalid FLUX 3 prompt upsampler reference count or aspect ratio');
 end;
 case aCount of
  1:Limit:=1024*1024;
  2:Limit:=724*724;
  else Limit:=512*512;
 end;
 Width:=max(32,round(aImage.Width/32.0)*32);
 Height:=max(32,round(aImage.Height/32.0)*32);
 if (TPasLLMInt64(Width)*Height)>Limit then begin
  Scale:=sqrt((TPasLLMInt64(aImage.Width)*aImage.Height)/Limit);
  Width:=max(32,trunc((aImage.Width/Scale)/32.0)*32);
  Height:=max(32,trunc((aImage.Height/Scale)/32.0)*32);
  if (TPasLLMInt64(Width)*Height)>Limit then begin
   if Width=32 then begin
    Height:=((Limit div Width) div 32)*32;
   end else begin
    Width:=((Limit div Height) div 32)*32;
   end;
  end;
 end;

 // The policy composites RGBA on white before Lanczos and an in-memory quality-92 JPEG round trip.
 RGB:=aImage;
 RGB.RGBA:=copy(aImage.RGBA);
 for Index:=0 to (length(RGB.RGBA) div 4)-1 do begin
  Alpha:=RGB.RGBA[Index*4+3];
  for Channel:=0 to 2 do begin
   RGB.RGBA[Index*4+Channel]:=((RGB.RGBA[Index*4+Channel]*Alpha)+(255*(255-Alpha))+127) div 255;
  end;
  RGB.RGBA[Index*4+3]:=255;
 end;
 RGB:=PasLLMImageResize(RGB,Width,Height,false);
 result.Width:=Width;
 result.Height:=Height;
 SetLength(result.RGB,PasLLMImageValueCount(Width,Height,3,1));

 // The round trip encodes like PIL with libjpeg at quality 92 and decodes with the own libjpeg-equal decoder, the
 // same on every target
 if not PasLLMSaveJPEGImage(@RGB.RGBA[0],Width,Height,Encoded,92,false,-1,true) then begin
  raise EPasLLMImage.Create('Unable to encode FLUX 3 JPEG reference');
 end;
 if (not PasLLMLoadJPEGImage(@Encoded[0],length(Encoded),Decoded,DecodedWidth,DecodedHeight,false,false)) or
    (DecodedWidth<>Width) or (DecodedHeight<>Height) then begin
  raise EPasLLMImage.Create('Unable to read FLUX 3 decoded JPEG');
 end;
 for Index:=0 to (TPasLLMSizeInt(Width)*Height)-1 do begin
  Move(Decoded[Index*4],result.RGB[Index*3],3);
 end;

end;

function GenerateCaption(const aDirectory:string;const aPrompt:TPasLLMUTF8String;const aImages:TPasLLMImageLayers;
                         const aExecution:TPasLLMImageExecution;const aLayout:boolean):TPasLLMUTF8String;
const ContextLimit=8192;
      OutputLimit=3584;
var Source:TPasLLMLanguageFile;
    Config:TPasJSONItemObject;
    Doc:TPasJSONItem;
    Stream:TFileStream;
    Template:TPinjaChatTemplate;
    Inputs:TPinjaChatTemplateInputs;
    Messages:TPasJSONItemArray;
    Message,Part:TPasJSONItemObject;
    Content:TPasJSONItemArray;
    Key,SystemText,Formatted,Caption:TPasLLMUTF8String;
    Sampling:TPasLLMImagePromptSampling;
    Images:TPasLLMImageLanguageInputs;
    Index:TPasLLMInt32;
    Penalty:TPasLLMFloat;
begin

 Stream:=TFileStream.Create(IncludeTrailingPathDelimiter(aDirectory)+'system_prompts.json',fmOpenRead or fmShareDenyWrite);
 try
  Doc:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   if length(aImages)=0 then begin
    Key:='t2i';
    Penalty:=1.5;
   end else begin
    Key:='i2i';
    Penalty:=0.0;
   end;
   if aLayout then begin
    Key:=Key+'_bbox';
   end;
   SystemText:=TPasJSON.GetString((Doc as TPasJSONItemObject).Properties[Key]);
  finally
   FreeAndNil(Doc);
  end;
 finally
  FreeAndNil(Stream);
 end;
 if SystemText='' then begin
  raise EPasLLMImage.Create('Missing FLUX 3 instruction in the prompt upsampler checkpoint');
 end;

 Source:=TPasLLMLanguageFile.Open(aDirectory);
 try
  if (not assigned(Source)) or (Source.Architecture<>'qwen3_5') or (Source.ChatTemplate='') then begin
   raise EPasLLMImage.Create('Expected a FLUX 3 Qwen3.5 prompt upsampler with a chat template');
  end;
  Config:=Source.Config.Properties['text_config'] as TPasJSONItemObject;
  if not assigned(Config) then begin
   raise EPasLLMImage.Create('Missing FLUX 3 prompt upsampler text configuration');
  end;

  // Render the shipped one-turn Qwen template with thinking disabled, as in BFL's policy.
  Template:=PasLLMOpenChatTemplate(Source.ChatTemplate);
  try
   Inputs:=TPinjaChatTemplateInputs.Create;
   try
    Inputs.AddGenerationPrompt:=true;
    Inputs.ThinkMode:=TPinjaChatTemplateThinkMode.Disable;
    Messages:=TPasJSONItemArray.Create;
    Inputs.Messages:=Messages;
    Message:=TPasJSONItemObject.Create;
    Messages.Add(Message);
    Message.Add('role',TPasJSONItemString.Create('system'));
    Message.Add('content',TPasJSONItemString.Create(SystemText));
    Message:=TPasJSONItemObject.Create;
    Messages.Add(Message);
    Message.Add('role',TPasJSONItemString.Create('user'));
    if length(aImages)=0 then begin
     Message.Add('content',TPasJSONItemString.Create(aPrompt));
    end else begin
     Content:=TPasJSONItemArray.Create;
     Message.Add('content',Content);
     for Index:=0 to length(aImages)-1 do begin
      Part:=TPasJSONItemObject.Create;
      Content.Add(Part);
      Part.Add('type',TPasJSONItemString.Create('image'));
     end;
     Part:=TPasJSONItemObject.Create;
     Content.Add(Part);
     Part.Add('type',TPasJSONItemString.Create('text'));
     if aLayout then begin
      Part.Add('text',TPasJSONItemString.Create('Reference images follow in attachment order: ref_image_0, ref_image_1, ...'#10+
               'User editing instruction: '+aPrompt+#10+'Decide the edit, imagine the target image, and output the annotation record.'));
     end else begin
      Part.Add('text',TPasJSONItemString.Create('Reference images follow in order (the first image, the second image, ...).'#10+
               'User request: '+aPrompt+#10+'Output the caption.'));
     end;
    end;
    Formatted:=PasLLMRenderChatTemplate(Template,Inputs);
   finally
    FreeAndNil(Inputs);
   end;
  finally
   FreeAndNil(Template);
  end;

  SetLength(Images,length(aImages));
  for Index:=0 to high(aImages) do begin
   Images[Index]:=Flux3PreparePromptReference(aImages[Index],length(aImages));
  end;
  Sampling:=Default(TPasLLMImagePromptSampling);
  Sampling.ContextLimit:=ContextLimit;
  Sampling.OutputLimit:=OutputLimit;
  Sampling.Presence:=Penalty;
  Sampling.StopOnEndOfText:=true;
  Caption:=PasLLMImagePromptGenerate(Source,Formatted,Images,Sampling,0,aExecution);
 finally
  FreeAndNil(Source);
 end;

 result:=PUCUUTF8Trim(Caption);
 if result='' then begin
  raise EPasLLMImage.Create('FLUX 3 prompt upsampler returned an empty caption');
 end;

end;

function Flux3ExpandPrompt(const aDirectory:string;const aPrompt:TPasLLMUTF8String;const aImages:TPasLLMImageLayers;
                           const aExecution:TPasLLMImageExecution;const aExplicitBoxes:boolean):TPasLLMUTF8String;
var Locked:TPasJSONItemArray;
    Caption,Input:TPasLLMUTF8String;
    Finished:boolean;
    Index:TPasLLMInt32;
    Boundary:TPasLLMSizeInt;
begin

 // The published generator skips expansion when the policy cannot process an extreme aspect ratio.
 for Index:=0 to length(aImages)-1 do begin
  aImages[Index].Validate;
  if max(aImages[Index].Width,aImages[Index].Height)/min(aImages[Index].Width,aImages[Index].Height)>200.0 then begin
   result:=aPrompt;
   exit;
  end;
 end;

 Locked:=Flux3SplitLayout(aPrompt,Caption);
 try
  if aExplicitBoxes and assigned(Locked) and (Locked.Count>0) then begin
   Finished:=false;
  end else if not Flux3RecognizeLayout(Locked,Caption,Finished) then begin
   FreeAndNil(Locked);
  end;
  if Finished then begin
   result:=aPrompt;
   exit;
  end;

  if assigned(Locked) then begin
   if (not aExplicitBoxes) and (copy(Caption,1,17)='ORIGINAL PROMPT:'#10) then begin
    Boundary:=pos(#10#10'LOCKED BOUNDING-BOX ANNOTATIONS ',Caption);
    if Boundary>17 then begin
     Caption:=copy(Caption,18,Boundary-18);
    end;
   end;
   Input:='ORIGINAL PROMPT:'#10+PUCUUTF8Trim(Caption)+#10#10+
          'LOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at '+
          'the top-left). This is an authoritative JSON list of dictionaries'+
          '; preserve every supplied identity, provenance value, null, and coordinate exactly:'#10+Flux3RenderRows(Locked);
   result:=Flux3Reconcile(GenerateCaption(aDirectory,Input,aImages,aExecution,true),Locked);
  end else begin
   result:=GenerateCaption(aDirectory,aPrompt,aImages,aExecution,false);
  end;
 finally
  FreeAndNil(Locked);
 end;

end;

end.
