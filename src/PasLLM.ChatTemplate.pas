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
unit PasLLM.ChatTemplate;
{$i PasLLM.inc}

interface

uses PinjaChatTemplate,PasJSON,PasLLM.Types;

function PasLLMOpenChatTemplate(const aSource:TPasLLMUTF8String):TPinjaChatTemplate;
function PasLLMRenderChatTemplate(const aTemplate:TPinjaChatTemplate;const aInputs:TPinjaChatTemplateInputs):TPasLLMUTF8String;
function PasLLMParseQwenToolCall(const aText:TPasLLMUTF8String):TPasJSONItemObject;
function PasLLMParseInklingToolCall(const aHeader,aText:TPasLLMUTF8String):TPasJSONItemObject;
function PasLLMParseTaggedToolCall(const aText:TPasLLMUTF8String;const aGemma:boolean):TPasJSONItemObject;

implementation

uses SysUtils,PasDblStrUtils,PasLLM.ChatTemplate.Gemma4,PasLLM.ChatTemplate.LFM3,PasLLM.ChatTemplate.Ministral;

const EffortPosition='pasllm_inkling_effort_position';
      EffortText='pasllm_inkling_effort_text';

// Decode the function body between the two tool-call tokens.
function PasLLMParseQwenToolCall(const aText:TPasLLMUTF8String):TPasJSONItemObject;
const ParameterEnd='</parameter>';
var Cursor,ValueStart,ValueEnd:TPasLLMSizeInt;
    Name,Parameter:TPasLLMUTF8String;
    Arguments:TPasJSONItemObject;

 procedure SkipSpace;
 begin
  while (Cursor<=length(aText)) and (aText[Cursor] in [#9,#10,#13,' ']) do begin
   inc(Cursor);
  end;
 end;

 function Consume(const aTag:TPasLLMUTF8String):boolean;
 begin
  result:=copy(aText,Cursor,length(aTag))=aTag;
  if result then begin
   inc(Cursor,length(aTag));
  end;
 end;

 function ReadName(const aPrefix:TPasLLMUTF8String;out aName:TPasLLMUTF8String):boolean;
 var Start:TPasLLMSizeInt;
 begin

  if not Consume(aPrefix) then begin
   result:=false;
   exit;
  end;
  Start:=Cursor;
  while (Cursor<=length(aText)) and (aText[Cursor]>' ') and (not (aText[Cursor] in ['<','>'])) do begin
   inc(Cursor);
  end;

  aName:=copy(aText,Start,Cursor-Start);
  result:=(length(aName)>0) and Consume('>');

 end;

begin

 result:=nil;
 Cursor:=1;
 SkipSpace;
 if not ReadName('<function=',Name) then begin
  exit;
 end;

 Arguments:=TPasJSONItemObject.Create;
 try
  SkipSpace;
  while not Consume('</function>') do begin

   if (not ReadName('<parameter=',Parameter)) or assigned(Arguments.Properties[Parameter]) then begin
    exit;
   end;
   ValueStart:=Cursor;
   Cursor:=pos(ParameterEnd,aText,Cursor);
   if Cursor=0 then begin
    exit;
   end;
   ValueEnd:=Cursor;
   inc(Cursor,length(ParameterEnd));

   // Strip only the framing line breaks. Spaces and embedded newlines belong to the argument.
   if (ValueStart<ValueEnd) and (aText[ValueStart]=#13) then begin
    inc(ValueStart);
   end;
   if (ValueStart<ValueEnd) and (aText[ValueStart]=#10) then begin
    inc(ValueStart);
   end;
   if (ValueEnd>ValueStart) and (aText[ValueEnd-1]=#10) then begin
    dec(ValueEnd);
    if (ValueEnd>ValueStart) and (aText[ValueEnd-1]=#13) then begin
     dec(ValueEnd);
    end;
   end;

   Arguments.Add(Parameter,TPasJSONItemString.Create(copy(aText,ValueStart,ValueEnd-ValueStart)));
   SkipSpace;
  end;

  SkipSpace;
  if Cursor>length(aText) then begin
   result:=TPasJSONItemObject.Create;
   result.Add('name',TPasJSONItemString.Create(Name));
   result.Add('arguments',Arguments);
   Arguments:=nil;
  end;
 finally
  FreeAndNil(Arguments);
 end;

end;

// Inkling repeats the recipient in the JSON envelope and calls the argument object "args".
function PasLLMParseInklingToolCall(const aHeader,aText:TPasLLMUTF8String):TPasJSONItemObject;
var Item,Name,Arguments:TPasJSONItem;
    Envelope:TPasJSONItemObject;
begin

 result:=nil;
 if aHeader='' then begin
  exit;
 end;

 try
  Item:=TPasJSON.Parse(aText,[],TPasJSONEncoding.UTF8);
 except
  on EPasJSONSyntaxError do begin
   exit;
  end;
 end;

 try
  if not (Item is TPasJSONItemObject) then begin
   exit;
  end;

  // Only dispatch a complete envelope addressed to the same tool in both places.
  Envelope:=TPasJSONItemObject(Item);
  Name:=Envelope.Properties['name'];
  Arguments:=Envelope.Properties['args'];
  if (Name is TPasJSONItemString) and (TPasJSON.GetString(Name)=aHeader) and (Arguments is TPasJSONItemObject) then begin
   result:=TPasJSONItemObject.Create;
   result.Add('name',Name.Clone);
   result.Add('arguments',Arguments.Clone);
  end;
 finally
  FreeAndNil(Item);
 end;

end;

// Extract the function name and decode the argument object emitted by each model.
function PasLLMParseTaggedToolCall(const aText:TPasLLMUTF8String;const aGemma:boolean):TPasJSONItemObject;
const QuoteTag='<|"|>';
var Name,Body,JSONText:TPasLLMUTF8String;
    Cursor,Start,Stop,First:TPasLLMSizeInt;
    Arguments:TPasJSONItem;
    AtKey:boolean;

 procedure AppendString(const aValue:TPasLLMUTF8String);
 var Quoted:TPasJSONItemString;
 begin
  Quoted:=TPasJSONItemString.Create(aValue);
  try
   JSONText:=JSONText+TPasJSON.Stringify(Quoted);
  finally
   FreeAndNil(Quoted);
  end;
 end;
begin

 result:=nil;
 if aGemma then begin
  if copy(aText,1,5)<>'call:' then begin
   exit;
  end;
  Start:=pos('{',aText,6);
  if Start=0 then begin
   exit;
  end;
  Name:=copy(aText,6,Start-6);
  Body:=copy(aText,Start,MaxInt);
  // Quote bare property names (including Unicode or hyphens) and preserve punctuation inside delimited strings.
  Cursor:=1;
  JSONText:='';
  AtKey:=false;
  while Cursor<=length(Body) do begin

   if (Body[Cursor]='<') and (copy(Body,Cursor,length(QuoteTag))=QuoteTag) then begin
    First:=Cursor+length(QuoteTag);
    Stop:=pos(QuoteTag,Body,First);
    if Stop=0 then begin
     exit;
    end;
    AppendString(copy(Body,First,Stop-First));
    Cursor:=Stop+length(QuoteTag);
    AtKey:=false;
    continue;
   end;

   if AtKey and (ord(Body[Cursor])>32) then begin
    Stop:=Cursor;
    while (Stop<=length(Body)) and (not (Body[Stop] in [':',',','{','}','[',']','"','<'])) do begin
     inc(Stop);
    end;
    if (Stop>Cursor) and (Stop<=length(Body)) and (Body[Stop]=':') then begin
     AppendString(Trim(copy(Body,Cursor,Stop-Cursor)));
     Cursor:=Stop;
    end;
    AtKey:=false;
   end;

   if ord(Body[Cursor])>32 then begin
    AtKey:=Body[Cursor] in ['{',','];
   end;
   JSONText:=JSONText+Body[Cursor];
   inc(Cursor);

  end;

 end else begin
  Start:=pos('[ARGS]',aText);
  if Start=0 then begin
   exit;
  end;
  Name:=copy(aText,1,Start-1);
  JSONText:=copy(aText,Start+6,MaxInt);
 end;

 if Name='' then begin
  exit;
 end;
 try
  Arguments:=TPasJSON.Parse(JSONText,[],TPasJSONEncoding.UTF8);
 except
  on EPasJSONSyntaxError do begin
   exit;
  end;
 end;
 if Arguments is TPasJSONItemObject then begin
  result:=TPasJSONItemObject.Create;
  result.Add('name',TPasJSONItemString.Create(Name));
  result.Add('arguments',Arguments);
 end else begin
  FreeAndNil(Arguments);
 end;

end;

function PasLLMOpenChatTemplate(const aSource:TPasLLMUTF8String):TPinjaChatTemplate;
var Source:TPasLLMUTF8String;
begin

 Source:=aSource;
 if pos('<|content_invoke_tool_json|>',Source)>0 then begin

  // Pinja already emits compact JSON. Tuple arguments would replace the input to the filter.
  Source:=StringReplace(Source,'tojson(sort_keys=true, separators=(",", ":"))','tojson',[rfReplaceAll]);
  Source:=StringReplace(Source,'tojson(separators=(",", ":"))','tojson',[rfReplaceAll]);

  // Read each sorted key/value pair explicitly and keep JSON braces outside the template delimiter.
  Source:=StringReplace(Source,'for key, value in args | dictsort(case_sensitive=true)','for pair in args | dictsort',[]);
  Source:=StringReplace(Source,'(key | tojson) ~ ":" ~ (value | tojson)','(pair[0] | tojson) ~ ":" ~ (pair[1] | tojson)',[]);
  Source:=StringReplace(Source,'"}}<|end_message|>"','"}" ~ "}<|end_message|>"',[]);

 end;
 if IsMinistralChat(Source) then begin
  Source:=PrepareMinistralChat(Source);
 end;
 if (pos('<function=',Source)>0) and (pos('<tool_response>',Source)>0) then begin

  // Pinja binds key and value directly when iterating a mapping. Its loop has no previtem or nextitem.
  Source:=StringReplace(Source,'in tool_call.arguments|items','in tool_call.arguments',[rfReplaceAll]);
  Source:=StringReplace(Source,'loop.previtem and loop.previtem.role','not loop.first and messages[loop.index0 - 1].role',[rfReplaceAll]);
  Source:=StringReplace(Source,'loop.nextitem.role','messages[loop.index0 + 1].role',[rfReplaceAll]);

 end;

 if pos('<|image_pad|>',Source)>0 then begin

  // Grouped literals need the list form for Pinja to see every alternative.
  Source:=StringReplace(Source,'not in (''xhigh'', ''medium'', ''low'')','not in [''xhigh'', ''medium'', ''low'']',[]);

 end else if (pos('<|unused_200054|>',Source)>0) and (pos('macro emit_thinking_effort()',Source)>0) then begin

  // Pinja expects the closing brace immediately after the final entry in a dictionary.
  Source:=StringReplace(Source,'else "function"),','else "function")',[]);
  Source:=StringReplace(Source,'in ("text", "input_text")','in ["text", "input_text"]',[]);
  Source:=StringReplace(Source,'in ("image", "input_image", "image_url")','in ["image", "input_image", "image_url"]',[]);
  Source:=StringReplace(Source,'in ("user", "tool")','in ["user", "tool"]',[]);
  Source:=StringReplace(Source,'in ("audio", "input_audio", "audio_url")','in ["audio", "input_audio", "audio_url"]',[]);

  // Keep the first non-system message and decimal formatting independent of loop scoping and Str().
  Source:=StringReplace(Source,'not state.effort_emitted and message.role != "system"',
                               'loop.index0 == '+EffortPosition,[]);
  Source:=StringReplace(Source,'if not state.effort_emitted -%}','if '+EffortPosition+' < 0 -%}',[]);
  Source:=StringReplace(Source,'{{ num }}','{{ '+EffortText+' }}',[]);

 end;
 result:=TPinjaChatTemplate.Create(Source,'','');

end;

function PasLLMRenderChatTemplate(const aTemplate:TPinjaChatTemplate;const aInputs:TPinjaChatTemplateInputs):TPasLLMUTF8String;
var Context:TPasJSONItemObject;
    Saved,Effort:TPasJSONItem;
    Messages:TPasJSONItemArray;
    Options:TPinjaChatTemplateOptions;
    Name:TPasLLMUTF8String;
    Value:TPasLLMDouble;
    Index,Position:TPasLLMSizeInt;
begin

 if IsMinistralChat(aTemplate.Template) then begin
  result:=RenderMinistralChat(aTemplate,aInputs);
  exit;
 end;
 if (pos('macro referenced_tool_to_json(name)',aTemplate.Template)>0) and (pos('<tool_call>',aTemplate.Template)>0) then begin
  result:=RenderLFM3Chat(aInputs);
  exit;
 end;
 if (pos('<|tool_call>call:',aTemplate.Template)>0) and (pos('<|turn>',aTemplate.Template)>0) then begin
  result:=RenderGemma4Chat(aInputs);
  exit;
 end;

 // These templates render calls and responses themselves and require the original message roles and fields.
 Options:=aTemplate.CreateDefaultOptions;
 if ((pos('<function=',aTemplate.Template)>0) and (pos('<tool_response>',aTemplate.Template)>0)) or
    (pos('<|content_invoke_tool_json|>',aTemplate.Template)>0) then begin
  Exclude(Options,TPinjaChatTemplateOption.ApplyPolyfills);
 end;

 if pos(EffortPosition,aTemplate.Template)=0 then begin
  result:=aTemplate.Apply(aInputs,Options);
  exit;
 end;

 // The original template emits the effort message before the first non-system turn, or at the end.
 Messages:=aInputs.Messages as TPasJSONItemArray;
 Position:=-1;
 for Index:=0 to Messages.Count-1 do begin
  if TPasJSON.GetString((Messages.Items[Index] as TPasJSONItemObject).Properties['role'])<>'system' then begin
   Position:=Index;
   break;
  end;
 end;

 Saved:=aInputs.ExtraContext;
 if assigned(Saved) then begin
  Context:=Saved.Clone as TPasJSONItemObject;
 end else begin
  Context:=TPasJSONItemObject.Create;
 end;
 try

  // The template validates named effort levels and numeric bounds. Format its selected value as a decimal.
  Effort:=Context.Properties['reasoning_effort'];
  Value:=0.9;
  if Effort is TPasJSONItemNumber then begin
   Value:=TPasJSON.GetNumber(Effort);
  end else if Effort is TPasJSONItemString then begin
   Name:=Trim(TPasJSON.GetString(Effort));
   if Name='none' then begin
    Value:=0.0;
   end else if Name='minimal' then begin
    Value:=0.1;
   end else if Name='low' then begin
    Value:=0.2;
   end else if Name='medium' then begin
    Value:=0.7;
   end else if (Name='xhigh') or (Name='max') then begin
    Value:=0.99;
   end;
  end;

  Context.Add(EffortPosition,TPasJSONItemNumber.Create(Position));
  Context.Add(EffortText,TPasJSONItemString.Create(ConvertDoubleToString(Value,omStandard)));
  aInputs.ExtraContext:=Context;
  result:=aTemplate.Apply(aInputs,Options);

 finally
  aInputs.ExtraContext:=Saved;
  FreeAndNil(Context);
 end;

end;

end.
