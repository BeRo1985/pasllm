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
unit PasLLM.Arch.QwenImage.Prompt;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.Image,PasLLM.Image.Prompt;

type TPasLLMQwenImageRewriteResult=record
      Prompt:TPasLLMUTF8String;
      Ratio:TPasLLMUTF8String;
      RatioFollow:TPasLLMUTF8String;
      Parsed:boolean;
     end;

function PasLLMQwenImageParseRewrite(const aRaw:TPasLLMUTF8String;const aEdit:boolean):TPasLLMQwenImageRewriteResult;
function PasLLMQwenImageFormatRewrite(const aTemplate,aSystem,aPrompt:TPasLLMUTF8String;const aImages:TPasLLMInt32):TPasLLMUTF8String;
function PasLLMQwenImageRewrite(const aDirectory:string;const aPrompt:TPasLLMUTF8String;const aReferences:TPasLLMImageLayers;
                                const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;const aMaximum:TPasLLMInt32=0;
                                const aTemperature:TPasLLMFloat=1.0;
                                const aTokenObserver:TPasLLMImagePromptTokenObserver=nil):TPasLLMQwenImageRewriteResult;

implementation

uses Classes,SysUtils,Math,PasJSON,PUCU,PinjaChatTemplate,PasLLM.Arch.Language,PasLLM.Loader.Language,
     PasLLM.ChatTemplate,PasLLM.Image.Resize;

function PasLLMQwenImageParseRewrite(const aRaw:TPasLLMUTF8String;const aEdit:boolean):TPasLLMQwenImageRewriteResult;
var Answer,Prompt:TPasLLMUTF8String;
    First,Index,Depth,Tag:TPasLLMSizeInt;
    Quoted,Escaped:boolean;
    ObjectValue:TPasJSONItem;
    Fields:TPasJSONItemObject;
begin

 result:=Default(TPasLLMQwenImageRewriteResult);
 Tag:=pos('</think>',aRaw);
 if Tag>0 then begin
  Answer:=copy(aRaw,Tag+length('</think>'),MaxInt);
 end else if pos('<think>',aRaw)>0 then begin
  exit;
 end else begin
  Answer:=aRaw;
 end;
 Answer:=PUCUUTF8Trim(Answer);
 result.Prompt:=Answer;

 // The final valid object wins. Quoted and escaped braces may occur in the caption itself.
 First:=0;
 Depth:=0;
 Quoted:=false;
 Escaped:=false;
 for Index:=1 to length(Answer) do begin
  if Quoted then begin
   if Escaped then begin
    Escaped:=false;
   end else if Answer[Index]='\' then begin
    Escaped:=true;
   end else if Answer[Index]='"' then begin
    Quoted:=false;
   end;
  end else if Answer[Index]='"' then begin
   Quoted:=true;
  end else if Answer[Index]='{' then begin
   if Depth=0 then begin
    First:=Index;
   end;
   inc(Depth);
  end else if (Answer[Index]='}') and (Depth>0) then begin
   dec(Depth);
   if Depth=0 then begin
    try
     ObjectValue:=TPasJSON.Parse(copy(Answer,First,Index-First+1),[],TPasJSONEncoding.UTF8);
    except
     on EPasJSONSyntaxError do begin
      continue;
     end;
    end;

    try
     if ObjectValue is TPasJSONItemObject then begin
      Fields:=TPasJSONItemObject(ObjectValue);
      Prompt:='';
      if Fields.Properties['rewritten_prompt'] is TPasJSONItemString then begin
       Prompt:=TPasJSON.GetString(Fields.Properties['rewritten_prompt']);
      end;
      if Prompt='' then begin
       if Fields.Properties['rewrited_prompt'] is TPasJSONItemString then begin
        Prompt:=TPasJSON.GetString(Fields.Properties['rewrited_prompt']);
       end;
      end;
      Prompt:=PUCUUTF8Trim(Prompt);
      if Prompt<>'' then begin
       result.Prompt:=Prompt;
       result.Parsed:=true;
       result.Ratio:=PUCUUTF8Trim(TPasJSON.GetString(Fields.Properties['wh_ratio']));
       if aEdit then begin
        result.RatioFollow:=PUCUUTF8Trim(TPasJSON.GetString(Fields.Properties['ratio_follow']));
       end;
      end;
     end;
    finally
     FreeAndNil(ObjectValue);
    end;
   end;
  end;
 end;

end;

function PrepareReference(const aImage:TPasLLMImagePixels):TPasLLMLanguageImage;
const Limit=1024*1024;
var Pixels:TPasLLMImagePixels;
    Count,Index:TPasLLMSizeInt;
    Scale:TPasLLMDouble;
begin

 aImage.Validate;
 Count:=TPasLLMSizeInt(aImage.Width)*aImage.Height;
 if Count>Limit then begin
  Scale:=sqrt(Limit/TPasLLMDouble(Count));
  Pixels:=PasLLMImageResize(aImage,max(1,trunc(aImage.Width*Scale)),max(1,trunc(aImage.Height*Scale)),false);
 end else begin
  Pixels:=aImage;
 end;

 // PIL's convert('RGB') discards the alpha channel before the PE vision processor.
 result.Width:=Pixels.Width;
 result.Height:=Pixels.Height;
 SetLength(result.RGB,PasLLMImageValueCount(Pixels.Width,Pixels.Height,3,1));
 for Index:=0 to (length(result.RGB) div 3)-1 do begin
  Move(Pixels.RGBA[Index*4],result.RGB[Index*3],3);
 end;

end;

function PasLLMQwenImageFormatRewrite(const aTemplate,aSystem,aPrompt:TPasLLMUTF8String;const aImages:TPasLLMInt32):TPasLLMUTF8String;
var Template:TPinjaChatTemplate;
    Inputs:TPinjaChatTemplateInputs;
    Messages,Content:TPasJSONItemArray;
    Part:TPasJSONItemObject;
    Index:TPasLLMInt32;

 function AddMessage(const aRole:TPasLLMUTF8String):TPasJSONItemArray;
 var Message:TPasJSONItemObject;
 begin

  Message:=TPasJSONItemObject.Create;
  Messages.Add(Message);
  Message.Add('role',TPasJSONItemString.Create(aRole));
  result:=TPasJSONItemArray.Create;
  Message.Add('content',result);

 end;

 procedure AddText(const aText:TPasLLMUTF8String);
 var Part:TPasJSONItemObject;
 begin

  Part:=TPasJSONItemObject.Create;
  Content.Add(Part);
  Part.Add('type',TPasJSONItemString.Create('text'));
  Part.Add('text',TPasJSONItemString.Create(aText));

 end;

begin

 Template:=PasLLMOpenChatTemplate(aTemplate);
 try
  Inputs:=TPinjaChatTemplateInputs.Create;
  try
   Inputs.AddGenerationPrompt:=true;
   Inputs.ThinkMode:=TPinjaChatTemplateThinkMode.Enable;
   Messages:=TPasJSONItemArray.Create;
   Inputs.Messages:=Messages;
   Content:=AddMessage('system');
   AddText(aSystem);
   Content:=AddMessage('user');
   for Index:=0 to aImages-1 do begin
    Part:=TPasJSONItemObject.Create;
    Content.Add(Part);
    Part.Add('type',TPasJSONItemString.Create('image'));
   end;
   AddText(aPrompt);
   result:=PasLLMRenderChatTemplate(Template,Inputs);
  finally
   FreeAndNil(Inputs);
  end;
 finally
  FreeAndNil(Template);
 end;

end;

function PasLLMQwenImageRewrite(const aDirectory:string;const aPrompt:TPasLLMUTF8String;const aReferences:TPasLLMImageLayers;
                                const aSeed:TPasLLMUInt64;const aExecution:TPasLLMImageExecution;const aMaximum:TPasLLMInt32;
                                const aTemperature:TPasLLMFloat;
                                const aTokenObserver:TPasLLMImagePromptTokenObserver):TPasLLMQwenImageRewriteResult;
var Source:TPasLLMLanguageFile;
    Stream:TFileStream;
    Config:TPasJSONItemObject;
    SystemText,Formatted,Raw:TPasLLMUTF8String;
    Sampling:TPasLLMImagePromptSampling;
    Images:TPasLLMImageLanguageInputs;
    Index:TPasLLMInt32;
begin

 Stream:=TFileStream.Create(IncludeTrailingPathDelimiter(aDirectory)+'system_prompt.txt',fmOpenRead or fmShareDenyWrite);
 try
  if (Stream.Size<=0) or (Stream.Size>High(LongInt)) then begin
   raise EReadError.Create('Qwen-Image prompt enhancer needs a readable system instruction');
  end;
  SetLength(SystemText,Stream.Size);
  Stream.ReadBuffer(SystemText[1],length(SystemText));
  SystemText:=PUCUUTF8Trim(SystemText);
 finally
  FreeAndNil(Stream);
 end;

 Source:=TPasLLMLanguageFile.Open(aDirectory);
 try
  if (not assigned(Source)) or (Source.Architecture<>'qwen3_5') or (Source.ChatTemplate='') or (SystemText='') then begin
   raise EPasLLMImage.Create('Expected a Qwen-Image 2.1 Qwen3.5 prompt enhancer with a system instruction and chat template');
  end;
  Config:=Source.Config.Properties['text_config'] as TPasJSONItemObject;
  if not assigned(Config) then begin
   raise EPasLLMImage.Create('Missing Qwen-Image 2.1 prompt enhancer text configuration');
  end;

  Formatted:=PasLLMQwenImageFormatRewrite(Source.ChatTemplate,SystemText,aPrompt,length(aReferences));

  // These are the two separately trained experts' published inference settings.
  SetLength(Images,length(aReferences));
  for Index:=0 to high(aReferences) do begin
   Images[Index]:=PrepareReference(aReferences[Index]);
  end;
  Sampling:=Default(TPasLLMImagePromptSampling);
  Sampling.Temperature:=aTemperature;
  Sampling.TopK:=20;
  Sampling.TopP:=0.95;
  Sampling.SkipSpecialTokens:=true;
  Sampling.TokenObserver:=aTokenObserver;
  Sampling.ContextLimit:=TPasJSON.GetInt64(Config.Properties['max_position_embeddings'],262144);
  if length(aReferences)=0 then begin
   Sampling.OutputLimit:=16256;
   Sampling.Presence:=1.5;
  end else begin
   Sampling.OutputLimit:=24000;
  end;
  if aMaximum<>0 then begin
   Sampling.OutputLimit:=aMaximum;
  end;
  Raw:=PasLLMImagePromptGenerate(Source,Formatted,Images,Sampling,aSeed,aExecution);
  result:=PasLLMQwenImageParseRewrite(Raw,length(aReferences)>0);
 finally
  FreeAndNil(Source);
 end;

end;

end.
