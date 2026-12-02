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
unit PasLLM.ChatTemplate.Ministral;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PinjaChatTemplate;

function IsMinistralChat(const aSource:TPasLLMUTF8String):boolean;
function PrepareMinistralChat(const aSource:TPasLLMUTF8String):TPasLLMUTF8String;
function RenderMinistralChat(const aTemplate:TPinjaChatTemplate;const aInputs:TPinjaChatTemplateInputs):TPasLLMUTF8String;

implementation

uses SysUtils,PasJSON,PUCU,PasLLM.ChatTemplate.JSON;

const GroupVariable='pasllm_ministral_groups';
      ToolsVariable='pasllm_ministral_tools';
      FirstUserVariable='pasllm_ministral_first_user';

function IsMinistralChat(const aSource:TPasLLMUTF8String):boolean;
begin
 result:=(pos('You are Ministral-3-3B-Instruct-2512',aSource)>0) and
         (pos('[AVAILABLE_TOOLS]',aSource)>0) and (pos('[TOOL_RESULTS]',aSource)>0) and
         ((pos('ns_agg.current_group',aSource)>0) or (pos(GroupVariable,aSource)>0) or
          (pos('Unsloth template fixes',aSource)>0));
end;

// Pinja leaves whitespace around comments and generation tags. Apply the Jinja trim flags.
function TrimBlocks(const aSource:TPasLLMUTF8String):TPasLLMUTF8String;
var Index,Written:TPasLLMSizeInt;
begin

 result:=aSource;
 Index:=1;
 Written:=0;

 while Index<=length(aSource) do begin

  if (Index+2<=length(aSource)) and (aSource[Index]='{') and (aSource[Index+1] in ['%','#','{']) and
     (aSource[Index+2]='-') then begin
   while (Written>0) and (result[Written] in [#9..#13,' ']) do begin
    dec(Written);
   end;
  end;

  inc(Written);
  result[Written]:=aSource[Index];
  inc(Index);

  if (Index>=4) and (aSource[Index-1]='}') and (aSource[Index-2] in ['%','#','}']) and (aSource[Index-3]='-') then begin
   while (Index<=length(aSource)) and (aSource[Index] in [#9..#13,' ']) do begin
    inc(Index);
   end;
  end;

 end;

 SetLength(result,Written);

end;

function PrepareMinistralChat(const aSource:TPasLLMUTF8String):TPasLLMUTF8String;
var First,Last:TPasLLMSizeInt;
begin

 result:=aSource;
 if pos('ns_agg.current_group',result)>0 then begin

  // Substitute the message groups assembled from consecutive turns.
  First:=pos('{%- set ns_agg =',result);
  Last:=pos('{%- set loop_messages = ns_agg.messages %}',result);
  if (First>0) and (Last>=First) then begin
   delete(result,First,Last-First);
   result:=StringReplace(result,'loop_messages = ns_agg.messages','loop_messages = '+GroupVariable,[]);
  end;

  // Read the prepared dates while retaining the model's default system message.
  First:=pos('{%- set today =',result);
  Last:=pos('{%- set default_system_message =',result);
  if (First>0) and (Last>First) then begin
   delete(result,First,Last-First);
  end;

  result:=StringReplace(result,'if not ns.available_tools_emitted','if loop.index0 == '+FirstUserVariable,[]);

 end;

 // Pinja binds user macro arguments by position. The upstream calls use their parameter names.
 result:=StringReplace(result,'render_content(content=','render_content(',[rfReplaceAll]);
 result:=StringReplace(result,', context_name=',', ',[rfReplaceAll]);
 result:=StringReplace(result,', supported_types_desc=',', ',[rfReplaceAll]);
 result:=StringReplace(result,', support_images=',', ',[rfReplaceAll]);
 result:=StringReplace(result,'elif support_images and block','elif context_name == ''user message content'' and block',[]);

 // The tool JSON filter preserves UTF-8 and puts spaces between fields.
 result:=StringReplace(result,'(ns_t.tools| tojson)',ToolsVariable,[]);
 result:=StringReplace(result,'(tools| tojson)',ToolsVariable,[]);
 result:=TrimBlocks(result);

end;

function Field(const aObject:TPasJSONItem;const aName:TPasLLMUTF8String):TPasJSONItem;
begin
 if aObject is TPasJSONItemObject then begin
  result:=TPasJSONItemObject(aObject).Properties[aName];
 end else begin
  result:=nil;
 end;
end;

function Role(const aMessage:TPasJSONItem):TPasLLMUTF8String;
begin
 result:=TPasJSON.GetString(Field(aMessage,'role'));
 if result='developer' then begin
  result:='system';
 end;
end;

// Combine runs of text with two line breaks, flushing them on either side of an image.
function MergeGroup(const aMessages:TPasJSONItemArray;const aFirst,aEnd:TPasLLMSizeInt):TPasJSONItemObject;
var Chunks,Calls:TPasJSONItemArray;
    Content,Block,FunctionCalls:TPasJSONItem;
    Text,Kind:TPasLLMUTF8String;
    Index,Part:TPasLLMSizeInt;

 procedure AddText(const aText:TPasLLMUTF8String);
 begin
  if aText<>'' then begin
   if Text<>'' then begin
    Text:=Text+#10#10;
   end;
   Text:=Text+aText;
  end;
 end;

 procedure FlushText;
 var Chunk:TPasJSONItemObject;
 begin
  if Text<>'' then begin
   Chunk:=TPasJSONItemObject.Create;
   Chunks.Add(Chunk);
   Chunk.Add('type',TPasJSONItemString.Create('text'));
   Chunk.Add('text',TPasJSONItemString.Create(Text));
   // Preserve the text and image sequence across all turns of the same role.
   Text:='';
  end;
 end;

begin

 result:=TPasJSONItemObject.Create;
 try
  result.Add('role',TPasJSONItemString.Create(Role(aMessages.Items[aFirst])));
  Chunks:=TPasJSONItemArray.Create;
  Calls:=TPasJSONItemArray.Create;
  try

   Text:='';
   for Index:=aFirst to aEnd-1 do begin
    Content:=Field(aMessages.Items[Index],'content');
    if Content is TPasJSONItemString then begin
     AddText(TPasJSON.GetString(Content));
    end else if Content is TPasJSONItemArray then begin
     for Part:=0 to TPasJSONItemArray(Content).Count-1 do begin
      Block:=TPasJSONItemArray(Content).Items[Part];
      Kind:=TPasJSON.GetString(Field(Block,'type'));
      if Kind='text' then begin
       AddText(TPasJSON.GetString(Field(Block,'text')));
      end else begin
       FlushText;
       Chunks.Add(Block.Clone);
      end;
     end;
    end;

    FunctionCalls:=Field(aMessages.Items[Index],'tool_calls');
    if FunctionCalls is TPasJSONItemArray then begin
     for Part:=0 to TPasJSONItemArray(FunctionCalls).Count-1 do begin
      Calls.Add(TPasJSONItemArray(FunctionCalls).Items[Part].Clone);
     end;
    end;
   end;

   // Plain text remains a string. Mixed content retains its ordered chunks.
   if Chunks.Count=0 then begin
    result.Add('content',TPasJSONItemString.Create(Text));
   end else begin
    FlushText;
    result.Add('content',Chunks);
    Chunks:=nil;
   end;

   if Calls.Count>0 then begin
    result.Add('tool_calls',Calls);
    Calls:=nil;
   end;

  finally
   FreeAndNil(Calls);
   FreeAndNil(Chunks);
  end;
 except
  FreeAndNil(result);
  raise;
 end;

end;

function GroupMessages(const aMessages:TPasJSONItemArray):TPasJSONItemArray;
var First,Last:TPasLLMSizeInt;
    Kind:TPasLLMUTF8String;
begin

 result:=TPasJSONItemArray.Create;
 try
  First:=0;
  while First<aMessages.Count do begin
   Kind:=Role(aMessages.Items[First]);
   Last:=First+1;

   if Kind='tool' then begin
    result.Add(aMessages.Items[First].Clone);
   end else begin
    if Kind<>'system' then begin
     while (Last<aMessages.Count) and (Role(aMessages.Items[Last])=Kind) do begin
      inc(Last);
     end;
    end;
    result.Add(MergeGroup(aMessages,First,Last));
   end;

   First:=Last;
  end;
 except
  FreeAndNil(result);
  raise;
 end;

end;

function ToolsText(const aTools:TPasJSONItemArray;const aNormalize:boolean):TPasLLMUTF8String;
var Index:TPasLLMSizeInt;
    Tool,Func,Description,Parameters:TPasJSONItem;
    Kind,Name:TPasLLMUTF8String;
begin

 if not aNormalize then begin
  result:=PasLLMChatJSON(aTools);
  exit;
 end;

 result:='[';
 for Index:=0 to aTools.Count-1 do begin
  Tool:=aTools.Items[Index];
  Func:=Field(Tool,'function');
  Kind:=TPasJSON.GetString(Field(Tool,'type'),'function');
  Name:=TPasJSON.GetString(Field(Func,'name'));
  Description:=Field(Func,'description');
  Parameters:=Field(Func,'parameters');

  if Index>0 then begin
   result:=result+', ';
  end;
  result:=result+'{"type": '+PasLLMChatQuote(Kind)+', "function": {"name": '+PasLLMChatQuote(Name)+', "description": ';
  if assigned(Description) and not (Description is TPasJSONItemNull) then begin
   result:=result+PasLLMChatJSON(Description);
  end else begin
   result:=result+'""';
  end;
  result:=result+', "parameters": ';
  if assigned(Parameters) and not (Parameters is TPasJSONItemNull) then begin
   result:=result+PasLLMChatJSON(Parameters);
  end else begin
   result:=result+'{}';
  end;
  result:=result+'}}';
 end;
 result:=result+']';

end;

// The template applies Jinja's string filter to tool results, including lists and dictionaries.
function PythonQuoted(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
var Quote:AnsiChar;
    Index,First:TPasLLMInt32;
    Code:TPasLLMUInt32;
begin

 if (pos('''',aText)>0) and (pos('"',aText)=0) then begin
  Quote:='"';
 end else begin
  Quote:='''';
 end;

 result:=Quote;
 Index:=1;
 while Index<=length(aText) do begin
  First:=Index;
  Code:=PUCUUTF8CodeUnitGetCharAndInc(aText,Index);

  if (Code=ord(Quote)) or (Code=ord('\')) then begin
   result:=result+'\'+AnsiChar(Code);
  end else if Code=9 then begin
   result:=result+'\t';
  end else if Code=10 then begin
   result:=result+'\n';
  end else if Code=13 then begin
   result:=result+'\r';
  end else if (Code<>32) and (PUCUUnicodeGetCategoryFromTable(Code) in
                              [PUCUUnicodeCategoryCn,PUCUUnicodeCategoryZs..PUCUUnicodeCategoryCs]) then begin
   if Code<$100 then begin
    result:=result+'\x'+LowerCase(IntToHex(Code,2));
   end else if Code<$10000 then begin
    result:=result+'\u'+LowerCase(IntToHex(Code,4));
   end else begin
    result:=result+'\U'+LowerCase(IntToHex(Code,8));
   end;
  end else begin
   result:=result+copy(aText,First,Index-First);
  end;
 end;
 result:=result+Quote;

end;

function PythonValue(const aItem:TPasJSONItem):TPasLLMUTF8String;
var Index:TPasLLMSizeInt;
    Values:TPasJSONItemArray;
    ObjectValue:TPasJSONItemObject;
begin

 if aItem is TPasJSONItemArray then begin
  Values:=TPasJSONItemArray(aItem);
  result:='[';
  for Index:=0 to Values.Count-1 do begin
   if Index>0 then begin
    result:=result+', ';
   end;
   result:=result+PythonValue(Values.Items[Index]);
  end;
  result:=result+']';
 end else if aItem is TPasJSONItemObject then begin
  ObjectValue:=TPasJSONItemObject(aItem);
  result:='{';
  for Index:=0 to ObjectValue.Count-1 do begin
   if Index>0 then begin
    result:=result+', ';
   end;
   result:=result+PythonQuoted(ObjectValue.Keys[Index])+': '+PythonValue(ObjectValue.Values[Index]);
  end;
  result:=result+'}';
 end else if aItem is TPasJSONItemString then begin
  result:=PythonQuoted(TPasJSON.GetString(aItem));
 end else if aItem is TPasJSONItemBoolean then begin
  if TPasJSON.GetBoolean(aItem) then begin
   result:='True';
  end else begin
   result:='False';
  end;
 end else if aItem is TPasJSONItemNumber then begin
  result:=PasLLMChatJSON(aItem);
 end else begin
  result:='None';
 end;

end;

procedure PrepareMessages(const aMessages:TPasJSONItemArray);
var Index,Part:TPasLLMSizeInt;
    Calls,Func,Arguments,Message,Content:TPasJSONItem;
    Encoded:TPasLLMUTF8String;
begin

 for Index:=0 to aMessages.Count-1 do begin

  // A structured tool response uses the template's string representation.
  Message:=aMessages.Items[Index];
  if Role(Message)='tool' then begin
   Content:=Field(Message,'content');
   if assigned(Content) and not (Content is TPasJSONItemString) then begin
    Encoded:=PythonValue(Content);
    TPasJSONItemObject(Message).Properties['content']:=TPasJSONItemString.Create(Encoded);
   end;
  end;

  // Function arguments retain JSON syntax inside the call markers.
  Calls:=Field(Message,'tool_calls');
  if Calls is TPasJSONItemArray then begin
   for Part:=0 to TPasJSONItemArray(Calls).Count-1 do begin
    Func:=Field(TPasJSONItemArray(Calls).Items[Part],'function');
    Arguments:=Field(Func,'arguments');
    if (Func is TPasJSONItemObject) and assigned(Arguments) and not (Arguments is TPasJSONItemString) then begin
     Encoded:=PasLLMChatJSON(Arguments);
     TPasJSONItemObject(Func).Properties['arguments']:=TPasJSONItemString.Create(Encoded);
    end;
   end;
  end;

 end;

end;

function RenderMinistralChat(const aTemplate:TPinjaChatTemplate;const aInputs:TPinjaChatTemplateInputs):TPasLLMUTF8String;
var Inputs:TPinjaChatTemplateInputs;
    Messages,Groups:TPasJSONItemArray;
    Context:TPasJSONItemObject;
    Normalize:boolean;
    Index:TPasLLMSizeInt;
begin

 Normalize:=pos(GroupVariable,aTemplate.Template)>0;
 Inputs:=TPinjaChatTemplateInputs.Create;
 try

  // Preserve the caller's clock and special tokens for the model template.
  Inputs.Now:=aInputs.Now;
  Inputs.BosToken:=aInputs.BosToken;
  Inputs.EosToken:=aInputs.EosToken;
  Inputs.AddGenerationPrompt:=aInputs.AddGenerationPrompt;
  Context:=TPasJSONItemObject.Create;
  Inputs.ExtraContext:=Context;

  // Normalize a private copy of the conversation before rendering.
  if not (aInputs.Messages is TPasJSONItemArray) then begin
   raise EConvertError.Create('Ministral chat requires an array of messages');
  end;
  Messages:=aInputs.Messages.Clone as TPasJSONItemArray;
  Inputs.Messages:=Messages;
  PrepareMessages(Messages);

  if Normalize then begin

   Groups:=GroupMessages(Messages);
   Context.Add(GroupVariable,Groups);
   Index:=0;
   while (Index<Groups.Count) and (Role(Groups.Items[Index])<>'user') do begin
    inc(Index);
   end;
   Context.Add(FirstUserVariable,TPasJSONItemNumber.Create(Index));

   Context.Add('today',TPasJSONItemString.Create(FormatDateTime('yyyy-mm-dd',Inputs.Now)));
   Context.Add('yesterday',TPasJSONItemString.Create(FormatDateTime('yyyy-mm-dd',Inputs.Now-1)));

  end;

  // Expose the tool list in the release-specific format.
  if aInputs.Tools is TPasJSONItemArray then begin
   Inputs.Tools:=aInputs.Tools.Clone;
   Context.Add(ToolsVariable,TPasJSONItemString.Create(ToolsText(TPasJSONItemArray(aInputs.Tools),Normalize)));
  end;

  result:=aTemplate.Apply(Inputs,aTemplate.CreateDefaultOptions-[TPinjaChatTemplateOption.ApplyPolyfills]);

 finally
  FreeAndNil(Inputs);
 end;

end;

end.
