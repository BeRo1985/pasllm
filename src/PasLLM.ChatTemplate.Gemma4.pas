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
unit PasLLM.ChatTemplate.Gemma4;
{$i PasLLM.inc}

interface

uses PasJSON,PinjaChatTemplate,PasLLM.Types;

function RenderGemma4Chat(const aInputs:TPinjaChatTemplateInputs):TPasLLMUTF8String;

implementation

uses Classes,SysUtils;

const StringMarker='<|"|>';

function Field(const aObject:TPasJSONItem;const aName:TPasLLMUTF8String):TPasJSONItem;
begin
 if aObject is TPasJSONItemObject then begin
  result:=TPasJSONItemObject(aObject).Properties[aName];
 end else begin
  result:=nil;
 end;
end;

function TextField(const aObject:TPasJSONItem;const aName:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 result:=TPasJSON.GetString(Field(aObject,aName));
end;

function Join(const aLeft,aRight:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 if (aLeft='') or (aRight='') then begin
  result:=aLeft+aRight;
 end else begin
  result:=(aLeft+',')+aRight;
 end;
end;

function Quoted(const aText:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 result:=(StringMarker+aText)+StringMarker;
end;

function SortedKeys(const aObject:TPasJSONItemObject):TStringList;
var Index:TPasLLMInt32;
begin
 result:=TStringList.Create;
 for Index:=0 to aObject.Count-1 do begin
  result.Add(aObject.Keys[Index]);
 end;
 result.Sort;
end;

// Format values using the model's string delimiters and sorted object fields.
function Argument(const aValue:TPasJSONItem;const aQuoteKeys:boolean=false):TPasLLMUTF8String;
var Keys:TStringList;
    Key,EncodedKey:TPasLLMUTF8String;
    Index:TPasLLMInt32;
begin

 if aValue is TPasJSONItemString then begin
  result:=Quoted(TPasJSON.GetString(aValue));
 end else if aValue is TPasJSONItemObject then begin
  result:='';
  Keys:=SortedKeys(TPasJSONItemObject(aValue));
  try
   for Index:=0 to Keys.Count-1 do begin
    Key:=Keys[Index];
    EncodedKey:=Key;
    if aQuoteKeys then begin
     EncodedKey:=Quoted(Key);
    end;
    result:=Join(result,(EncodedKey+':')+Argument(Field(aValue,Key),aQuoteKeys));
   end;
  finally
   FreeAndNil(Keys);
  end;
  result:=('{'+result)+'}';
 end else if aValue is TPasJSONItemArray then begin
  result:='';
  for Index:=0 to TPasJSONItemArray(aValue).Count-1 do begin
   result:=Join(result,Argument(TPasJSONItemArray(aValue).Items[Index],aQuoteKeys));
  end;
  result:=('['+result)+']';
 end else if assigned(aValue) then begin
  result:=TPasJSON.Stringify(aValue);
 end else begin
  result:='null';
 end;

end;

function Schema(const aDefinition:TPasJSONItem;const aRoot:boolean):TPasLLMUTF8String;forward;

function SchemaProperties(const aObject:TPasJSONItemObject;const aFilter:boolean):TPasLLMUTF8String;
var Keys:TStringList;
    Key:TPasLLMUTF8String;
    Index:TPasLLMInt32;
begin

 result:='';
 Keys:=SortedKeys(aObject);
 try
  for Index:=0 to Keys.Count-1 do begin
   Key:=Keys[Index];
   if aFilter and ((Key='description') or (Key='type') or (Key='properties') or (Key='required') or (Key='nullable')) then begin
    continue;
   end;
   result:=Join(result,(Key+':')+Schema(Field(aObject,Key),false));
  end;
 finally
  FreeAndNil(Keys);
 end;
 result:=('{'+result)+'}';

end;

function ArrayItems(const aObject:TPasJSONItemObject):TPasLLMUTF8String;
var Keys:TStringList;
    Key,Value:TPasLLMUTF8String;
    Item:TPasJSONItem;
    Index,TypeIndex:TPasLLMInt32;
begin

 result:='';
 Keys:=SortedKeys(aObject);
 try
  for Index:=0 to Keys.Count-1 do begin
   Key:=Keys[Index];
   Item:=Field(aObject,Key);
   if Item is TPasJSONItemNull then begin
    continue;
   end;

   if (Key='properties') and (Item is TPasJSONItemObject) then begin
    Value:=SchemaProperties(TPasJSONItemObject(Item),false);
   end else if (Key='type') and (Item is TPasJSONItemString) then begin
    Value:=Quoted(UpperCase(TPasJSON.GetString(Item)));
   end else if (Key='type') and (Item is TPasJSONItemArray) then begin
    Value:='';
    for TypeIndex:=0 to TPasJSONItemArray(Item).Count-1 do begin
     Value:=Join(Value,Quoted(UpperCase(TPasJSON.GetString(TPasJSONItemArray(Item).Items[TypeIndex]))));
    end;
    Value:=('['+Value)+']';
   end else begin
    Value:=Argument(Item,true);
   end;
   result:=Join(result,(Key+':')+Value);
  end;
 finally
  FreeAndNil(Keys);
 end;
 result:=('{'+result)+'}';

end;

function Schema(const aDefinition:TPasJSONItem;const aRoot:boolean):TPasLLMUTF8String;
var Kind:TPasLLMUTF8String;
    Properties,Item:TPasJSONItem;
begin

 result:='';
 Kind:=UpperCase(TextField(aDefinition,'type'));
 if (not aRoot) and (TextField(aDefinition,'description')<>'') then begin
  result:='description:'+Quoted(TextField(aDefinition,'description'));
 end;
 Item:=Field(aDefinition,'enum');
 if (Kind='STRING') and (Item is TPasJSONItemArray) and (TPasJSONItemArray(Item).Count>0) then begin
  result:=Join(result,'enum:'+Argument(Item,true));
 end;
 Item:=Field(aDefinition,'items');
 if (Kind='ARRAY') and (Item is TPasJSONItemObject) and (TPasJSONItemObject(Item).Count>0) then begin
  result:=Join(result,'items:'+ArrayItems(TPasJSONItemObject(Item)));
 end;
 if TPasJSON.GetBoolean(Field(aDefinition,'nullable'),false) then begin
  result:=Join(result,'nullable:true');
 end;

 // Object schemas describe each named parameter before the required list and the type.
 Properties:=Field(aDefinition,'properties');
 if (Properties is TPasJSONItemObject) and ((TPasJSONItemObject(Properties).Count>0) or (not aRoot)) then begin
  result:=Join(result,'properties:'+SchemaProperties(TPasJSONItemObject(Properties),false));
 end else if (not aRoot) and (Kind='OBJECT') and (aDefinition is TPasJSONItemObject) then begin
  result:=Join(result,'properties:'+SchemaProperties(TPasJSONItemObject(aDefinition),true));
 end;

 Item:=Field(aDefinition,'required');
 if (Item is TPasJSONItemArray) and (TPasJSONItemArray(Item).Count>0) then begin
  result:=Join(result,'required:'+Argument(Item));
 end;
 if Kind<>'' then begin
  result:=Join(result,'type:'+Quoted(Kind));
 end;
 result:=('{'+result)+'}';

end;

function ToolDeclaration(const aTool:TPasJSONItem):TPasLLMUTF8String;
var Func,Params,Response:TPasJSONItem;
begin

 Func:=Field(aTool,'function');
 Params:=Field(Func,'parameters');
 result:=(('<|tool>declaration:'+TextField(Func,'name'))+'{description:')+Quoted(TextField(Func,'description'));
 if (Params is TPasJSONItemObject) and (TPasJSONItemObject(Params).Count>0) then begin
  result:=(result+',parameters:')+Schema(Params,true);
 end;
 Response:=Field(Func,'response');
 if Response is TPasJSONItemObject then begin
  result:=result+',response:{';
  if TextField(Response,'description')<>'' then begin
   result:=((result+'description:')+Quoted(TextField(Response,'description')))+',';
  end;
  if SameText(TextField(Response,'type'),'object') then begin
   result:=(result+'type:')+Quoted('OBJECT')+'}';
  end;
 end;
 result:=result+'}<tool|>';

end;

function PlainContent(const aItem:TPasJSONItem;const aModel:boolean):TPasLLMUTF8String;
var Kind,Piece:TPasLLMUTF8String;
    Index,First,Last:TPasLLMInt32;
    Part:TPasJSONItem;
begin

 if aItem is TPasJSONItemArray then begin
  result:='';
  for Index:=0 to TPasJSONItemArray(aItem).Count-1 do begin
   Part:=TPasJSONItemArray(aItem).Items[Index];
   Kind:=TextField(Part,'type');
   if Kind='text' then begin
    Piece:=PlainContent(Field(Part,'text'),aModel);
   end else if (Kind='image') or (Kind='image_url') then begin
    Piece:='<|image|>';
   end else if (Kind='audio') or (Kind='input_audio') then begin
    Piece:='<|audio|>';
   end else begin
    raise EArgumentException.Create('Unsupported Gemma content type '+Kind);
   end;
   result:=result+Piece;
  end;
  exit;
 end;

 result:=TPasJSON.GetString(aItem);
 if aModel then begin
  First:=pos('<|channel>',result);
  while First>0 do begin
   Last:=pos('<channel|>',result,First+10);
   if Last=0 then begin
    SetLength(result,First-1);
    break;
   end;
   Delete(result,First,(Last+10)-First);
   First:=pos('<|channel>',result);
  end;
 end;
 result:=Trim(result);

end;

function RenderGemma4Chat(const aInputs:TPinjaChatTemplateInputs):TPasLLMUTF8String;
var Messages,Tools,Calls,Responses,Parts:TPasJSONItemArray;
    Msg,Func,Call,Args,Reply,Value,Part:TPasJSONItem;
    Role,Previous,NextRole,Kind,Name,Content,Reasoning,Media:TPasLLMUTF8String;
    Index,First,Next,LastUser,Item,Match:TPasLLMInt32;
    Think,Preserve,HasCalls,HasReplies:boolean;

 procedure AddReply(const aName:TPasLLMUTF8String;const aValue:TPasJSONItem);
 var Encoded:TPasLLMUTF8String;
 begin
  Encoded:=Argument(aValue);
  if not (aValue is TPasJSONItemObject) then begin
   Encoded:=('{value:'+Encoded)+'}';
  end;
  result:=(((result+'<|tool_response>response:')+aName)+Encoded)+'<tool_response|>';
  HasReplies:=true;
 end;

begin

 Messages:=aInputs.Messages as TPasJSONItemArray;
 Tools:=aInputs.Tools as TPasJSONItemArray;
 if (not assigned(Messages)) or (Messages.Count=0) then begin
  raise EArgumentException.Create('Expected Gemma chat messages');
 end;

 Think:=TPasJSON.GetBoolean(Field(aInputs.ExtraContext,'enable_thinking'),aInputs.ThinkMode=TPinjaChatTemplateThinkMode.Enable);
 Preserve:=TPasJSON.GetBoolean(Field(aInputs.ExtraContext,'preserve_thinking'),false);
 result:='<bos>';
 First:=0;
 Msg:=Messages.Items[0];
 Role:=TextField(Msg,'role');
 if Think or (assigned(Tools) and (Tools.Count>0)) or (Role='system') or (Role='developer') then begin
  result:=result+'<|turn>system'#10;
  if Think then begin
   result:=result+'<|think|>'#10;
  end;
  if (Role='system') or (Role='developer') then begin
   Value:=Field(Msg,'content');
   if Value is TPasJSONItemArray then begin
    Parts:=TPasJSONItemArray(Value);
    for Item:=0 to Parts.Count-1 do begin
     result:=(result+Trim(TextField(Parts.Items[Item],'text')))+' ';
    end;
   end else begin
    result:=result+PlainContent(Value,false);
   end;
   inc(First);
  end;
  if assigned(Tools) then begin
   for Item:=0 to Tools.Count-1 do begin
    result:=result+ToolDeclaration(Tools.Items[Item]);
   end;
  end;
  result:=result+'<turn|>'#10;
 end;

 LastUser:=-1;
 for Index:=First to Messages.Count-1 do begin
  if TextField(Messages.Items[Index],'role')='user' then begin
   LastUser:=Index;
  end;
 end;

 // Consecutive assistant messages around tool results share a single model turn.
 Previous:='';
 Index:=First;
 HasCalls:=false;
 HasReplies:=false;
 while Index<Messages.Count do begin
  Msg:=Messages.Items[Index];
  Role:=TextField(Msg,'role');
  if Role='assistant' then begin
   Role:='model';
  end;
  if Role='tool' then begin
   raise EArgumentException.Create('Gemma tool response is missing its assistant turn');
  end;

  if (Role<>'model') or (Previous<>'model') then begin
   result:=((result+'<|turn>')+Role)+#10;
  end;
  Calls:=Field(Msg,'tool_calls') as TPasJSONItemArray;
  HasCalls:=assigned(Calls) and (Calls.Count>0);
  HasReplies:=false;
  Reasoning:=TextField(Msg,'reasoning');
  if Reasoning='' then begin
   Reasoning:=TextField(Msg,'reasoning_content');
  end;
  if (Reasoning<>'') and ((Index>LastUser) or (Preserve and HasCalls)) then begin
   result:=((result+'<|channel>thought'#10)+Reasoning)+#10'<channel|>';
  end;

  if HasCalls then begin
   for Item:=0 to Calls.Count-1 do begin
    Func:=Field(Calls.Items[Item],'function');
    Args:=Field(Func,'arguments');
    if Args is TPasJSONItemObject then begin
     Content:=Argument(Args);
    end else if (not assigned(Args)) or (Args is TPasJSONItemNull) then begin
     Content:='{}';
    end else begin
     raise EArgumentException.Create('Expected object arguments for Gemma tool call');
    end;
    result:=(((result+'<|tool_call>call:')+TextField(Func,'name'))+Content)+'<tool_call|>';
   end;
  end;

  Responses:=Field(Msg,'tool_responses') as TPasJSONItemArray;
  if assigned(Responses) then begin
   for Item:=0 to Responses.Count-1 do begin
    Reply:=Responses.Items[Item];
    Name:=TextField(Reply,'name');
    if Name='' then begin
     Name:='unknown';
    end;
    AddReply(Name,Field(Reply,'response'));
   end;
  end;

  Next:=Index+1;
  while (Next<Messages.Count) and (TextField(Messages.Items[Next],'role')='tool') do begin
   Reply:=Messages.Items[Next];
   Name:=TextField(Reply,'name');
   if HasCalls then begin
    for Match:=0 to Calls.Count-1 do begin
     Call:=Calls.Items[Match];
     if (TextField(Call,'id')<>'') and (TextField(Call,'id')=TextField(Reply,'tool_call_id')) then begin
      Name:=TextField(Field(Call,'function'),'name');
      break;
     end;
    end;
   end;
   if Name='' then begin
    Name:='unknown';
   end;
   Value:=Field(Reply,'content');
   if Value is TPasJSONItemArray then begin
    Parts:=TPasJSONItemArray(Value);
    Content:='';
    Media:='';
    for Item:=0 to Parts.Count-1 do begin
     Part:=Parts.Items[Item];
     Kind:=TextField(Part,'type');
     if Kind='text' then begin
      Content:=Content+TextField(Part,'text');
     end else if (Kind='image') or (Kind='image_url') then begin
      Media:=Media+'<|image|>';
     end else if (Kind='audio') or (Kind='input_audio') then begin
      Media:=Media+'<|audio|>';
     end;
    end;
    Value:=TPasJSONItemString.Create(Content);
    try
     AddReply(Name,Value);
    finally
     FreeAndNil(Value);
    end;
    result:=result+Media;
   end else begin
    AddReply(Name,Value);
   end;
   inc(Next);
  end;

  Content:=PlainContent(Field(Msg,'content'),Role='model');
  result:=result+Content;
  NextRole:='';
  if Next<Messages.Count then begin
   NextRole:=TextField(Messages.Items[Next],'role');
  end;
  if HasCalls and (not HasReplies) then begin
   result:=result+'<|tool_response>';
  end else if not (((Role='model') and (NextRole='assistant')) or (HasReplies and (Content='') and (NextRole=''))) then begin
   result:=result+'<turn|>'#10;
  end;
  Previous:=Role;
  Index:=Next;
 end;

 if aInputs.AddGenerationPrompt then begin
  if (not HasReplies) and (not HasCalls) then begin
   result:=result+'<|turn>model'#10;
  end else if HasReplies and Think then begin
   result:=result+'<|channel>thought'#10;
  end;
 end;

end;

end.
