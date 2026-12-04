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
unit PasLLM.ChatTemplate.Qwen4;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PinjaChatTemplate,PasJSON;

type TPasLLMQwen4ChatSegment=record
      Text:TPasLLMUTF8String;
      AllowSpecial:boolean;
     end;
     PPasLLMQwen4ChatSegment=^TPasLLMQwen4ChatSegment;
     TPasLLMQwen4ChatSegments=array of TPasLLMQwen4ChatSegment;

function PasLLMQwen4ChatSegments(const aInputs:TPinjaChatTemplateInputs;const aKeepMediaOrder:boolean=false):TPasLLMQwen4ChatSegments;
procedure PasLLMQwen4TypeToolArguments(const aCall,aSchema:TPasJSONItemObject);

implementation

uses SysUtils,Math,PUCU,PasLLM.ChatTemplate.JSON;

function Field(const aItem:TPasJSONItem;const aKey:TPasLLMUTF8String):TPasJSONItem;
begin
 if aItem is TPasJSONItemObject then begin
  result:=TPasJSONItemObject(aItem).Properties[aKey];
 end else begin
  result:=nil;
 end;
end;

function Present(const aItem:TPasJSONItem):boolean;
begin
 result:=assigned(aItem) and (not (aItem is TPasJSONItemNull));
end;

// Convert XML parameter text only for types explicitly requested by the tool.
procedure PasLLMQwen4TypeToolArguments(const aCall,aSchema:TPasJSONItemObject);
var Arguments:TPasJSONItemObject;
    Properties,Types,Original,Parsed:TPasJSONItem;
    Index:TPasLLMSizeInt;
    TypeName:TPasLLMUTF8String;
    Value:TPasLLMDouble;
    Matches:boolean;

 function Accepts(const aType:TPasLLMUTF8String):boolean;
 var TypeIndex:TPasLLMSizeInt;
 begin
  if Types is TPasJSONItemArray then begin
   for TypeIndex:=0 to TPasJSONItemArray(Types).Count-1 do begin
    if TPasJSON.GetString(TPasJSONItemArray(Types).Items[TypeIndex])=aType then begin
     result:=true;
     exit;
    end;
   end;
  end;
  result:=TypeName=aType;
 end;

begin

 Arguments:=Field(aCall,'arguments') as TPasJSONItemObject;
 Properties:=Field(aSchema,'properties');
 if (not assigned(Arguments)) or (not (Properties is TPasJSONItemObject)) then begin
  exit;
 end;

 // Untyped fields, explicitly textual fields and failed conversions retain their exact original value.
 for Index:=0 to Arguments.Count-1 do begin
  Original:=Arguments.Values[Index];
  Types:=Field(Field(Properties,Arguments.Keys[Index]),'type');
  if (not (Original is TPasJSONItemString)) or (not Present(Types)) then begin
   continue;
  end;
  TypeName:=TPasJSON.GetString(Types);
  if Accepts('string') then begin
   continue;
  end;

  try
   Parsed:=TPasJSON.Parse(TPasJSONItemString(Original).Value,[],TPasJSONEncoding.UTF8);
  except
   on EPasJSONSyntaxError do begin
    continue;
   end;
  end;

  try
   if Parsed is TPasJSONItemNumber then begin
    Value:=TPasJSONItemNumber(Parsed).Value;
    Matches:=(not IsInfinite(Value)) and (not IsNan(Value)) and
             (Accepts('number') or (Accepts('integer') and (abs(Value)<9007199254740992.0) and (frac(Value)=0)));
   end else begin
    Matches:=((Parsed is TPasJSONItemBoolean) and Accepts('boolean')) or
             ((Parsed is TPasJSONItemArray) and Accepts('array')) or
             ((Parsed is TPasJSONItemObject) and Accepts('object')) or
             ((Parsed is TPasJSONItemNull) and Accepts('null'));
   end;

   if Matches then begin
    Arguments.Values[Index]:=Parsed;
    Parsed:=nil;
    FreeAndNil(Original);
   end;
  finally
   FreeAndNil(Parsed);
  end;
 end;

end;

function DataText(const aItem:TPasJSONItem):TPasLLMUTF8String;
begin
 if aItem is TPasJSONItemString then begin
  result:=TPasJSONItemString(aItem).Value;
 end else begin
  result:=PasLLMChatJSON(aItem);
 end;
end;

// Historical assistant fields discard Unicode whitespace only at the two outer text boundaries.
function TrimText(const aText:TPasLLMUTF8String;const aLeft,aRight:boolean):TPasLLMUTF8String;
var First,Last,Previous:TPasLLMInt32;

 function IsSpace(const aCode:TPasLLMUInt32):boolean;
 begin
  case aCode of
   $09..$0d,$1c..$20,$85,$a0,$1680,$2000..$200a,$2028,$2029,$202f,$205f,$3000:begin
    result:=true;
   end;
   else begin
    result:=false;
   end;
  end;
 end;

begin

 First:=1;
 Last:=length(aText)+1;

 if aLeft then begin
  while (First<Last) and IsSpace(PUCUUTF8CodeUnitGetChar(aText,First)) do begin
   PUCUUTF8Inc(aText,First);
  end;
 end;

 if aRight then begin
  while Last>First do begin
   Previous:=Last;
   PUCUUTF8Dec(aText,Previous);
   if not IsSpace(PUCUUTF8CodeUnitGetChar(aText,Previous)) then begin
    break;
   end;
   Last:=Previous;
  end;
 end;

 result:=copy(aText,First,Last-First);

end;

function ReasoningText(const aReasoning:TPasJSONItem):TPasLLMUTF8String;
var Parts:TPasJSONItemArray;
    Part,Kind:TPasJSONItem;
    Index:TPasLLMSizeInt;
begin

 if not Present(aReasoning) then begin
  result:='';
  exit;
 end;
 if not (aReasoning is TPasJSONItemArray) then begin
  result:=DataText(aReasoning);
  exit;
 end;

 // Reasoning content has a single text segment, even when supplied as several parts.
 result:='';
 Parts:=TPasJSONItemArray(aReasoning);
 for Index:=0 to Parts.Count-1 do begin
  Part:=Parts.Items[Index];
  Kind:=Field(Part,'type');
  if (Part is TPasJSONItemObject) and ((not Present(Kind)) or (TPasJSON.GetString(Kind)='text')) then begin
   result:=result+TPasJSON.GetString(Field(Part,'text'));
  end else begin
   result:=result+DataText(Part);
  end;
 end;

end;

function ReasoningEffort(const aInputs:TPinjaChatTemplateInputs):TPasLLMUTF8String;
var Mode:TPinjaChatTemplateThinkMode;
    Effort,Enabled:TPasJSONItem;
begin

 // Explicit generation options take precedence over the chat default.
 Mode:=aInputs.ThinkMode;
 Enabled:=Field(aInputs.ExtraContext,'enable_thinking');
 if Present(Enabled) then begin
  if not (Enabled is TPasJSONItemBoolean) then begin
   raise EConvertError.Create('Qwen4 enable_thinking must be boolean');
  end;
  if TPasJSON.GetBoolean(Enabled) then begin
   Mode:=TPinjaChatTemplateThinkMode.Enable;
  end else begin
   Mode:=TPinjaChatTemplateThinkMode.Disable;
  end;
 end;

 Effort:=Field(aInputs.ExtraContext,'reasoning_effort');
 if not Present(Effort) then begin
  if Mode=TPinjaChatTemplateThinkMode.Disable then begin
   result:='off';
   exit;
  end;
  result:='high';
  exit;
 end;

 // Ensure the presence of the closing thinking token agrees with the effort instruction.
 result:=TPasJSON.GetString(Effort);
 if (result<>'high') and (result<>'off') and (result<>'low') and (result<>'xhigh') then begin
  raise EConvertError.Create('Unsupported Qwen4 reasoning_effort');
 end;
 if ((Mode=TPinjaChatTemplateThinkMode.Enable) and (result='off')) or
    ((Mode=TPinjaChatTemplateThinkMode.Disable) and (result<>'off')) then begin
  raise EConvertError.Create('Conflicting Qwen4 thinking options');
 end;

end;

function CallBody(const aCall:TPasJSONItem):TPasLLMUTF8String;
var Definition,Arguments,Parsed:TPasJSONItem;
    Body,Text:TPasLLMUTF8String;
    Entries:TPasJSONItemArray;
    Index:TPasLLMSizeInt;

 procedure AddParameters(const aObject:TPasJSONItem);
 var Parameters:TPasJSONItemObject;
     ArgumentIndex:TPasLLMSizeInt;
 begin

  if not (aObject is TPasJSONItemObject) then begin
   raise EConvertError.Create('Qwen4 tool arguments must contain parameter objects');
  end;

  Parameters:=TPasJSONItemObject(aObject);
  for ArgumentIndex:=0 to Parameters.Count-1 do begin
   Body:=((Body+'<parameter=')+Parameters.Keys[ArgumentIndex])+'>'#10;
   Body:=(Body+DataText(Parameters.Values[ArgumentIndex]))+#10'</parameter>'#10;
  end;

 end;

begin

 Definition:=Field(aCall,'function');
 if not (Definition is TPasJSONItemObject) then begin
  Definition:=aCall;
 end;
 Body:=('<function='+TPasJSON.GetString(Field(Definition,'name')))+'>'#10;

 // OpenAI string arguments and structured arguments have the same continuous XML body.
 Arguments:=Field(Definition,'arguments');
 Parsed:=nil;
 try
  if Arguments is TPasJSONItemString then begin
   Text:=TrimText(TPasJSON.GetString(Arguments),true,true);
   if Text='' then begin
    Arguments:=nil;
   end else begin
    Parsed:=TPasJSON.Parse(Text,[],TPasJSONEncoding.UTF8);
    if not Present(Parsed) then begin
     raise EConvertError.Create('Qwen4 tool arguments require an object or an array of objects');
    end;
    Arguments:=Parsed;
   end;
  end;

  if Arguments is TPasJSONItemArray then begin
   Entries:=TPasJSONItemArray(Arguments);
   for Index:=0 to Entries.Count-1 do begin
    AddParameters(Entries.Items[Index]);
   end;
  end else if Present(Arguments) then begin
   AddParameters(Arguments);
  end;
 finally
  FreeAndNil(Parsed);
 end;

 result:=Body+'</function>'#10;

end;

function PasLLMQwen4ChatSegments(const aInputs:TPinjaChatTemplateInputs;const aKeepMediaOrder:boolean):TPasLLMQwen4ChatSegments;
var Segments:TPasLLMQwen4ChatSegments;
    Messages:TPasJSONItemArray;
    Message,Calls,Preserve,Reasoning:TPasJSONItem;
    Effort,Role:TPasLLMUTF8String;
    Count,Index,LastUser,CallIndex,ContentStart,PartIndex:TPasLLMSizeInt;
    Segment:PPasLLMQwen4ChatSegment;

 procedure Append(const aText:TPasLLMUTF8String;const aAllowSpecial:boolean);
 var Entry:PPasLLMQwen4ChatSegment;
 begin

  if aText='' then begin
   exit;
  end;
  if length(Segments)<=Count then begin
   SetLength(Segments,(Count*2)+16);
  end;

  Entry:=@Segments[Count];
  Entry^.Text:=aText;
  Entry^.AllowSpecial:=aAllowSpecial;
  inc(Count);

 end;

 procedure Content(const aValue:TPasJSONItem);
 var Parts:TPasJSONItemArray;
     Item:TPasJSONItem;
     Kind:TPasLLMUTF8String;
     Position:TPasLLMSizeInt;
 begin

  if not Present(aValue) then begin
   exit;
  end;
  if not (aValue is TPasJSONItemArray) then begin
   Append(DataText(aValue),false);
   exit;
  end;

  // Separate media placeholders and text parts before applying byte-pair encoding.
  Parts:=TPasJSONItemArray(aValue);
  for Position:=0 to Parts.Count-1 do begin
   Item:=Parts.Items[Position];
   if Item is TPasJSONItemString then begin
    Append(TPasJSONItemString(Item).Value,false);
    continue;
   end;

   Kind:=TPasJSON.GetString(Field(Item,'type'));
   if Kind='text' then begin
    Append(TPasJSON.GetString(Field(Item,'text')),false);
   end else if (Kind='image') or (Kind='image_url') then begin
    Append('<|vision_start|><|image_pad|><|vision_end|>',true);
   end else if (Kind='video') or (Kind='video_url') then begin
    Append('<|vision_start|><|video_pad|><|vision_end|>',true);
   end else if (Kind='audio') or (Kind='audio_url') then begin
    Append('<|audio_start|><|audio_pad|><|audio_end|>',true);
   end else begin
    raise EConvertError.Create('Unsupported Qwen4 content part '+Kind);
   end;
  end;

 end;

 procedure Tools;
 var Definitions:TPasJSONItemArray;
     Tool,Definition:TPasJSONItem;
     Position:TPasLLMSizeInt;
 begin

  if not Present(aInputs.Tools) then begin
   exit;
  end;
  Definitions:=aInputs.Tools as TPasJSONItemArray;
  if Definitions.Count=0 then begin
   exit;
  end;

  // The tool schemas belong to the initial reasoning-effort system turn.
  Append(#10#10,true);
  Append('# Tools'#10#10'You may call one or more functions to assist with the user query.'#10#10+
         'You are provided with function signatures within <tools></tools> XML tags:'#10'<tools>'#10,true);
  for Position:=0 to Definitions.Count-1 do begin
   Tool:=Definitions.Items[Position];
   if not (Tool is TPasJSONItemObject) then begin
    raise EConvertError.Create('Qwen4 tool definition must be an object');
   end;
   Definition:=Field(Tool,'function');
   if assigned(Definition) and (TPasJSON.GetString(Field(Tool,'type'))='function') then begin
    Append(PasLLMChatJSON(Tool),false);
   end else begin
    if not assigned(Definition) then begin
     Definition:=Tool;
    end;
    Append(('{"type": "function", "function": '+PasLLMChatJSON(Definition))+'}',false);
   end;
   Append(#10,true);
  end;

  // The example's call delimiters are control tokens. Its inner XML is one data segment.
  Append('</tools>'#10#10'If you choose to call a function, use exactly this format:'#10,true);
  Append('<tool_call>'#10,true);
  Append('<function={function-name}>'#10'<parameter={parameter-name}>'#10+
         '{parameter-value}'#10'</parameter>'#10'</function>'#10,false);
  Append('</tool_call>',true);

 end;

 procedure ToolResults(var aIndex:TPasLLMSizeInt);
 var First,Finish,Offset,Position,CallPosition,Rank:TPasLLMSizeInt;
     Order,Ranks:TPasLLMInt32DynamicArray;
     ID,CallID,Parts:TPasJSONItem;
     Key,Kind:TPasLLMUTF8String;
     Matched:boolean;
 begin

  // Find this uninterrupted run and retain its input order if any association is missing.
  First:=aIndex;
  Finish:=First+1;
  while (Finish<Messages.Count) and (TPasJSON.GetString(Field(Messages.Items[Finish],'role'))='tool') do begin
   inc(Finish);
  end;
  SetLength(Order,Finish-First);
  SetLength(Ranks,length(Order));
  Matched:=Calls is TPasJSONItemArray;

  for Offset:=0 to length(Order)-1 do begin
   Order[Offset]:=Offset;
   if not Matched then begin
    continue;
   end;

   // ForwardMultimodal receives attachments in input order. Keep such tool runs aligned with their payloads.
   Parts:=Field(Messages.Items[First+Offset],'content');
   if aKeepMediaOrder and (Parts is TPasJSONItemArray) then begin
    for Position:=0 to TPasJSONItemArray(Parts).Count-1 do begin
     Kind:=TPasJSON.GetString(Field(TPasJSONItemArray(Parts).Items[Position],'type'));
     if (Kind<>'') and (Kind<>'text') then begin
      Matched:=false;
      break;
     end;
    end;
    if not Matched then begin
     continue;
    end;
   end;

   ID:=Field(Messages.Items[First+Offset],'tool_call_id');
   if not assigned(ID) then begin
    ID:=Field(Messages.Items[First+Offset],'id');
   end;
   Rank:=-1;
   if Present(ID) then begin
    Key:=DataText(ID);
    for CallPosition:=0 to TPasJSONItemArray(Calls).Count-1 do begin
     CallID:=Field(TPasJSONItemArray(Calls).Items[CallPosition],'id');
     if Present(CallID) and (DataText(CallID)=Key) then begin
      Rank:=CallPosition;
      break;
     end;
    end;
   end;
   Ranks[Offset]:=Rank;
   Matched:=Rank>=0;
  end;

  // Sort matched replies stably by the assistant's call order, including repeated replies to a call.
  if Matched then begin
   for Offset:=1 to length(Order)-1 do begin
    Position:=Offset;
    while (Position>0) and (Ranks[Order[Position-1]]>Ranks[Offset]) do begin
     Order[Position]:=Order[Position-1];
     dec(Position);
    end;
    Order[Position]:=Offset;
   end;
  end;

  for Offset:=0 to length(Order)-1 do begin
   Append('<|im_start|>tool'#10,true);
   Content(Field(Messages.Items[First+Order[Offset]],'content'));
   Append(#10'<|im_end|>'#10,true);
  end;
  aIndex:=Finish;

 end;

begin

 Count:=0;
 Segments:=nil;
 Messages:=aInputs.Messages as TPasJSONItemArray;
 if not assigned(Messages) then begin
  raise EConvertError.Create('Missing Qwen4 chat messages');
 end;

 // When requested, retain the reasoning of the current task only.
 LastUser:=-1;
 Preserve:=Field(aInputs.ExtraContext,'preserve_thinking');
 if Present(Preserve) then begin
  if not (Preserve is TPasJSONItemBoolean) then begin
   raise EConvertError.Create('Qwen4 preserve_thinking must be boolean');
  end;
  if not TPasJSON.GetBoolean(Preserve) then begin
   for Index:=Messages.Count-1 downto 0 do begin
    if TPasJSON.GetString(Field(Messages.Items[Index],'role'))='user' then begin
     LastUser:=Index;
     break;
    end;
   end;
  end;
 end;

 // Qwen4 always prefixes a separate system turn with the selected reasoning effort.
 Effort:=ReasoningEffort(aInputs);
 Append('<|im_start|>system'#10,true);
 Append(('Reasoning effort is set to '+Effort)+'.',false);
 Tools;
 Append('<|im_end|>'#10,true);

 Calls:=nil;
 Index:=0;
 while Index<Messages.Count do begin

  Message:=Messages.Items[Index];
  Role:=TPasJSON.GetString(Field(Message,'role'));
  if Role='tool' then begin
   ToolResults(Index);
   continue;
  end;

  if Role='developer' then begin
   Role:='system';
  end;
  if (Role<>'assistant') and (Role<>'user') and (Role<>'system') then begin
   raise EConvertError.Create('Unsupported Qwen4 chat role '+Role);
  end;
  Append(('<|im_start|>'+Role)+#10,true);

  if Role='assistant' then begin

   // Serialize separate reasoning before the content, keeping all user-provided text ordinary.
   Reasoning:=Field(Message,'reasoning_content');
   if not assigned(Reasoning) then begin
    Reasoning:=Field(Message,'reasoning');
   end;
   Append('<think>',true);
   if Index>=LastUser then begin
    Append(TrimText(ReasoningText(Reasoning),true,true),false);
   end;
   Append('</think>',true);

   // Trim the outer text parts only. A media boundary stops the scan in either direction.
   ContentStart:=Count;
   Content(Field(Message,'content'));
   for PartIndex:=ContentStart to Count-1 do begin
    Segment:=@Segments[PartIndex];
    if Segment^.AllowSpecial then begin
     break;
    end;
    Segment^.Text:=TrimText(Segment^.Text,true,false);
    if Segment^.Text<>'' then begin
     break;
    end;
   end;
   for PartIndex:=Count-1 downto ContentStart do begin
    Segment:=@Segments[PartIndex];
    if Segment^.AllowSpecial then begin
     break;
    end;
    Segment^.Text:=TrimText(Segment^.Text,false,true);
    if Segment^.Text<>'' then begin
     break;
    end;
   end;

   // Each tool body is tokenized continuously, including parameter names and values.
   Calls:=Field(Message,'tool_calls');
   if Present(Calls) then begin
    for CallIndex:=0 to (Calls as TPasJSONItemArray).Count-1 do begin
     Append('<tool_call>'#10,true);
     Append(CallBody(TPasJSONItemArray(Calls).Items[CallIndex]),false);
     Append('</tool_call>',true);
    end;
   end;
   Append('<|im_end|>',true);
   Append(#10,true);

  end else begin
   Content(Field(Message,'content'));
   Append('<|im_end|>'#10,true);
  end;

  inc(Index);

 end;

 if aInputs.AddGenerationPrompt then begin
  Append('<|im_start|>assistant'#10,true);
  Append('<think>',true);
  if Effort='off' then begin
   Append('</think>',true);
  end;
 end;

 SetLength(Segments,Count);
 result:=Segments;

end;

end.
