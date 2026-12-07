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
unit PasLLM.ChatTemplate.LFM3;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PinjaChatTemplate;

function RenderLFM3Chat(const aInputs:TPinjaChatTemplateInputs):TPasLLMUTF8String;

implementation

uses SysUtils,PasJSON,PasLLM.ChatTemplate.JSON;

function Field(const aItem:TPasJSONItem;const aKey:TPasLLMUTF8String):TPasJSONItem;
begin
 if aItem is TPasJSONItemObject then begin
  result:=TPasJSONItemObject(aItem).Properties[aKey];
 end else begin
  result:=nil;
 end;
end;

// Jinja treats empty containers and zero numbers as false.
function Truth(const aItem:TPasJSONItem):boolean;
begin
 if aItem is TPasJSONItemObject then begin
  result:=TPasJSONItemObject(aItem).Count>0;
 end else if aItem is TPasJSONItemArray then begin
  result:=TPasJSONItemArray(aItem).Count>0;
 end else if aItem is TPasJSONItemString then begin
  result:=length(TPasJSONItemString(aItem).Value)>0;
 end else if aItem is TPasJSONItemNumber then begin
  result:=TPasJSONItemNumber(aItem).Value<>0;
 end else begin
  result:=TPasJSON.GetBoolean(aItem);
 end;
end;

function ValueText(const aItem:TPasJSONItem):TPasLLMUTF8String;
begin
 if aItem is TPasJSONItemString then begin
  result:=TPasJSONItemString(aItem).Value;
 end else begin
  result:=PasLLMChatJSON(aItem);
 end;
end;

function ContentItem(const aItem:TPasJSONItem):TPasLLMUTF8String;
var Kind:TPasLLMUTF8String;
    Value:TPasJSONItem;
begin
 Kind:=TPasJSON.GetString(Field(aItem,'type'));
 if Kind='image' then begin
  result:='<|vision_start|><|image|><|vision_end|>';
 end else if Kind='video' then begin
  result:='<|vision_start|><|video|><|vision_end|>';
 end else if Kind='text' then begin
  Value:=Field(aItem,'text');
  if Truth(Value) then begin
   result:=ValueText(Value);
  end else begin
   result:='';
  end;
 end else begin
  result:=ValueText(aItem);
 end;
end;

function Content(const aItem:TPasJSONItem):TPasLLMUTF8String;
var Index:TPasLLMSizeInt;
begin
 result:='';
 if aItem is TPasJSONItemArray then begin
  for Index:=0 to TPasJSONItemArray(aItem).Count-1 do begin
   result:=result+ContentItem(TPasJSONItemArray(aItem).Items[Index]);
  end;
 end else if assigned(aItem) and (not (aItem is TPasJSONItemNull)) then begin
  result:=ContentItem(aItem);
 end;
end;

function ToolFunction(const aTool:TPasJSONItem):TPasJSONItem;
begin
 result:=Field(aTool,'function');
 if not assigned(result) then begin
  result:=aTool;
 end;
end;

function ToolDescription(const aTool:TPasJSONItem):TPasLLMUTF8String;
var Definition:TPasJSONItemObject;
    Index:TPasLLMSizeInt;
begin
 Definition:=ToolFunction(aTool) as TPasJSONItemObject;
 result:='{';
 for Index:=0 to Definition.Count-1 do begin
  if Definition.Keys[Index]<>'defer_loading' then begin
   if length(result)>1 then begin
    result:=result+', ';
   end;
   result:=((result+PasLLMChatQuote(Definition.Keys[Index]))+': ')+PasLLMChatJSON(Definition.Values[Index]);
  end;
 end;
 result:=result+'}';
end;

function Descriptions(const aTools:TPasJSONItem;const aSkipDeferred:boolean):TPasLLMUTF8String;
var Index:TPasLLMSizeInt;
    Tool:TPasJSONItem;
begin
 if not (aTools is TPasJSONItemArray) then begin
  if aTools is TPasJSONItemObject then begin
   result:=ToolDescription(aTools);
   exit;
  end;
  result:=TPasJSON.GetString(aTools);
  exit;
 end;

 result:='';
 for Index:=0 to TPasJSONItemArray(aTools).Count-1 do begin
  Tool:=TPasJSONItemArray(aTools).Items[Index];
  if aSkipDeferred and (Truth(Field(Tool,'defer_loading')) or Truth(Field(ToolFunction(Tool),'defer_loading'))) then begin
   continue;
  end;
  if length(result)>0 then begin
   result:=result+#10;
  end;
  result:=result+ToolDescription(Tool);
 end;
end;

function ToolCalls(const aCalls:TPasJSONItem):TPasLLMUTF8String;
var Index,Argument:TPasLLMSizeInt;
    Definition,Arguments:TPasJSONItem;
    ObjectValue:TPasJSONItemObject;
    Text:TPasLLMUTF8String;
begin

 result:='';
 if not (aCalls is TPasJSONItemArray) then begin
  exit;
 end;
 for Index:=0 to TPasJSONItemArray(aCalls).Count-1 do begin

  // An encoded object must be parsed by the caller so individual parameters remain distinguishable.
  Definition:=ToolFunction(TPasJSONItemArray(aCalls).Items[Index]);
  Arguments:=Field(Definition,'arguments');
  if Arguments is TPasJSONItemString then begin
   Text:=Trim(TPasJSONItemString(Arguments).Value);
   if ((Text<>'') and (Text<>'{}')) and (Text<>'null') then begin
    raise EConvertError.Create('LFM3 tool call arguments must be a mapping');
   end;
  end;

  if Index>0 then begin
   result:=result+#10#10;
  end;
  result:=((result+'<tool_call>'#10'<function=')+TPasJSON.GetString(Field(Definition,'name')))+'>'#10;
  if Arguments is TPasJSONItemObject then begin
   ObjectValue:=TPasJSONItemObject(Arguments);
   for Argument:=0 to ObjectValue.Count-1 do begin
    result:=((result+'<parameter=')+ObjectValue.Keys[Argument])+'>'#10;
    result:=(result+ValueText(ObjectValue.Values[Argument]))+#10'</parameter>'#10;
   end;
  end;
  result:=result+'</function>'#10'</tool_call>';

 end;

end;

function ReferenceName(const aItem:TPasJSONItem):TPasLLMUTF8String;
begin
 if TPasJSON.GetString(Field(aItem,'type'))='tool_reference' then begin
  result:=TPasJSON.GetString(Field(aItem,'name'));
 end else begin
  result:='';
 end;
end;

function ResolveTool(const aTools:TPasJSONItem;const aName:TPasLLMUTF8String):TPasLLMUTF8String;
var Index:TPasLLMSizeInt;
    Tool:TPasJSONItem;
begin
 if aTools is TPasJSONItemArray then begin
  for Index:=TPasJSONItemArray(aTools).Count-1 downto 0 do begin
   Tool:=ToolFunction(TPasJSONItemArray(aTools).Items[Index]);
   if TPasJSON.GetString(Field(Tool,'name'))=aName then begin
    result:=ToolDescription(Tool);
    exit;
   end;
  end;
 end;
 raise EConvertError.Create('Unknown LFM3 tool reference '+aName);
end;

function ToolResponse(const aContent,aTools:TPasJSONItem):TPasLLMUTF8String;
var Index:TPasLLMSizeInt;
    Items:TPasJSONItemArray;
    Item,Tools:TPasJSONItem;
    Name:TPasLLMUTF8String;
    InsideTools:boolean;
begin

 // An already wrapped string is an entire tool response including its tags.
 if (aContent is TPasJSONItemString) and (pos('<tool_response>',TPasJSONItemString(aContent).Value)>0) then begin
  result:=TPasJSONItemString(aContent).Value;
  exit;
 end;

 result:='<tool_response>'#10;
 if aContent is TPasJSONItemArray then begin
  Items:=TPasJSONItemArray(aContent);
  InsideTools:=false;
  for Index:=0 to Items.Count-1 do begin

   Item:=Items.Items[Index];
   Name:=ReferenceName(Item);
   if InsideTools and (Name='') then begin
    result:=result+#10'</additional_tools>';
   end;
   if Index>0 then begin
    result:=result+#10;
   end;

   // Consecutive references share a single additional_tools block.
   if Name<>'' then begin
    if not InsideTools then begin
     result:=result+'<additional_tools>'#10;
    end;
    result:=result+ResolveTool(aTools,Name);
   end else begin
    Tools:=Field(Field(Item,'result'),'tools');
    if assigned(Tools) then begin
     result:=((result+'<additional_tools>'#10)+Descriptions(Tools,false))+#10'</additional_tools>';
    end else begin
     result:=result+Content(Item);
    end;
   end;
   InsideTools:=Name<>'';

  end;
  if InsideTools then begin
   result:=result+#10'</additional_tools>';
  end;
 end else begin
  result:=result+Content(aContent);
 end;

 result:=result+#10'</tool_response>';

end;

function AdditionalTools(const aMessage:TPasJSONItem):TPasLLMUTF8String;
var Tools:TPasJSONItem;
    Text:TPasLLMUTF8String;
begin

 Tools:=Field(aMessage,'additional_tools');
 if (not (Tools is TPasJSONItemArray)) and (not (Tools is TPasJSONItemObject)) then begin
  Tools:=Field(aMessage,'content');
 end;
 if not Truth(Tools) then begin
  result:='';
  exit;
 end;
 Text:=Descriptions(Tools,false);

 if Tools is TPasJSONItemString then begin
  if pos('<tool_response>',Text)>0 then begin
   result:=Text;
   exit;
  end;
  if pos('<additional_tools>',Text)>0 then begin
   result:=('<tool_response>'#10+Text)+#10'</tool_response>';
   exit;
  end;
 end;
 result:=('<tool_response>'#10'<additional_tools>'#10+Text)+#10'</additional_tools>'#10'</tool_response>';

end;

function Assistant(const aMessage:TPasJSONItem;const aKeepThinking:boolean):TPasLLMUTF8String;
const ThinkEnd='</think>';
      ContinueTag='CONTINUE_FINAL_MESSAGE_TAG ';
var Body:TPasLLMUTF8String;
    Source,Thinking:TPasJSONItem;
    Offset,Found,Last:TPasLLMSizeInt;
    ContinueFinal:boolean;
begin

 Source:=Field(aMessage,'content');
 if Truth(Source) then begin
  Body:=Content(Source);
 end else begin
  Body:='';
 end;

 // New turns can carry thinking in any of the three public message fields or within the content itself.
 result:='';
 if aKeepThinking then begin
  Thinking:=Field(aMessage,'thinking');
  if not assigned(Thinking) then begin
   Thinking:=Field(aMessage,'reasoning');
  end;
  if not assigned(Thinking) then begin
   Thinking:=Field(aMessage,'reasoning_content');
  end;
  if assigned(Thinking) then begin
   result:=('<think>'+TPasJSON.GetString(Thinking))+ThinkEnd;
  end else if (not (Source is TPasJSONItemString)) or (pos(ThinkEnd,Body)=0) then begin
   result:='<think></think>';
  end;
 end else begin

  // Past user turns retain the final answer following the last reasoning close tag.
  Last:=0;
  Offset:=1;
  repeat
   Found:=pos(ThinkEnd,Body,Offset);
   if Found>0 then begin
    Offset:=Found+length(ThinkEnd);
    Last:=Offset;
   end;
  until Found=0;
  if Last>0 then begin
   Body:=Trim(copy(Body,Last,MaxInt));
  end;
  result:='<think></think>';

 end;

 // Transformers moves its continuation sentinel behind any serialized calls.
 Offset:=(length(Body)-length(ContinueTag))+1;
 ContinueFinal:=(Offset>0) and (copy(Body,Offset,length(ContinueTag))=ContinueTag);
 if ContinueFinal then begin
  SetLength(Body,Offset-1);
 end;
 result:=(result+Body)+ToolCalls(Field(aMessage,'tool_calls'));
 if ContinueFinal then begin
  result:=result+ContinueTag;
 end;

end;

// Flatten one tool turn for merging adjacent fragments with the same call ID.
procedure AppendContent(const aGroup:TPasJSONItemArray;const aContent:TPasJSONItem);
var Index:TPasLLMSizeInt;
    Item:TPasJSONItemObject;
begin
 if aContent is TPasJSONItemArray then begin
  for Index:=0 to TPasJSONItemArray(aContent).Count-1 do begin
   aGroup.Add(TPasJSONItemArray(aContent).Items[Index].Clone);
  end;
 end else if aContent is TPasJSONItemString then begin
  if Truth(aContent) then begin
   Item:=TPasJSONItemObject.Create;
   aGroup.Add(Item);
   Item.Add('type',TPasJSONItemString.Create('text'));
   Item.Add('text',aContent.Clone);
  end;
 end else if assigned(aContent) and (not (aContent is TPasJSONItemNull)) then begin
  aGroup.Add(aContent.Clone);
 end;
end;

function RenderLFM3Chat(const aInputs:TPinjaChatTemplateInputs):TPasLLMUTF8String;
var Messages,Group:TPasJSONItemArray;
    Message,NextMessage,Item:TPasJSONItem;
    SystemText,Tools,Role,CallID:TPasLLMUTF8String;
    Index,First,LastUser:TPasLLMSizeInt;
    Preserve,Enable,Merge:boolean;
begin

 Messages:=aInputs.Messages as TPasJSONItemArray;
 if not assigned(Messages) then begin
  raise EArgumentException.Create('Missing LFM3 messages');
 end;
 result:=aInputs.BosToken;
 if length(result)=0 then begin
  result:='<|startoftext|>';
 end;

 // The first system message and all non-deferred tool descriptions share one system turn.
 SystemText:='';
 First:=0;
 if (Messages.Count>0) and (TPasJSON.GetString(Field(Messages.Items[0],'role'))='system') then begin
  Item:=Field(Messages.Items[0],'content');
  if Truth(Item) then begin
   SystemText:=Content(Item);
  end;
  First:=1;
 end;
 Tools:=Descriptions(aInputs.Tools,true);
 if length(Tools)>0 then begin
  if length(SystemText)>0 then begin
   SystemText:=SystemText+#10#10;
  end;
  SystemText:=((SystemText+'<tools>'#10)+Tools)+#10'</tools>';
 end;
 if length(SystemText)>0 then begin
  result:=((result+'<|im_start|>system'#10)+SystemText)+'<|im_end|>'#10;
 end;

 LastUser:=-1;
 for Index:=First to Messages.Count-1 do begin
  if TPasJSON.GetString(Field(Messages.Items[Index],'role'))='user' then begin
   LastUser:=Index;
  end;
 end;
 Preserve:=Truth(Field(aInputs.ExtraContext,'preserve_thinking'));

 // Merge same-ID tool fragments before writing their role and start/end markers.
 Group:=nil;
 try
  for Index:=First to Messages.Count-1 do begin

   Message:=Messages.Items[Index];
   Role:=TPasJSON.GetString(Field(Message,'role'));
   Item:=Field(Message,'content');
   Merge:=false;
   if ((Role='tool') and ((Index+1)<Messages.Count)) and (not Truth(Field(Message,'additional_tools'))) then begin
    NextMessage:=Messages.Items[Index+1];
    CallID:=TPasJSON.GetString(Field(Message,'tool_call_id'));
    Merge:=((CallID<>'') and (CallID=TPasJSON.GetString(Field(NextMessage,'tool_call_id')))) and
           ((TPasJSON.GetString(Field(NextMessage,'role'))='tool') and (not Truth(Field(NextMessage,'additional_tools'))));
   end;
   if Merge then begin
    if not assigned(Group) then begin
     Group:=TPasJSONItemArray.Create;
    end;
    AppendContent(Group,Item);
    continue;
   end;

   result:=((result+'<|im_start|>')+Role)+#10;
   if Role='assistant' then begin
    result:=result+Assistant(Message,Preserve or (Index>LastUser));
   end else if Role='tool' then begin
    if Truth(Field(Message,'additional_tools')) then begin
     result:=result+AdditionalTools(Message);
    end else if assigned(Group) and (Group.Count>0) then begin
     AppendContent(Group,Item);
     result:=result+ToolResponse(Group,aInputs.Tools);
    end else begin
     result:=result+ToolResponse(Item,aInputs.Tools);
    end;
    FreeAndNil(Group);
   end else if Truth(Item) then begin
    result:=result+Content(Item);
   end;
   result:=result+'<|im_end|>'#10;

  end;
 finally
  FreeAndNil(Group);
 end;

 if aInputs.AddGenerationPrompt then begin
  result:=result+'<|im_start|>assistant'#10'<think>';
  Enable:=aInputs.ThinkMode<>TPinjaChatTemplateThinkMode.Disable;
  Enable:=TPasJSON.GetBoolean(Field(aInputs.ExtraContext,'enable_thinking'),Enable);
  if not Enable then begin
   result:=result+'</think>';
  end;
 end;

end;

end.
