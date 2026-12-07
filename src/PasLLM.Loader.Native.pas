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
unit PasLLM.Loader.Native;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     PasJSON,
     PasLLM.Types,
     PasLLM.Tensor,
     PasLLM.SafeTensors;

type EPasLLMLoader=class(Exception);

     { TPasLLMNativeTensorSource }

     // Producer of the float values of one tensor, asked once while the file is written
     TPasLLMNativeTensorSource=class
      public
       constructor Create; virtual;
       destructor Destroy; override;
       procedure Produce(var aValues:TPasLLMFloatDynamicArray); virtual; abstract;
     end;

     TPasLLMNativeTensorEntry=record
      Name:TPasLLMUTF8String; // Tensor name in the native format
      Shape:TPasLLMSafeTensorsShape; // Logical shape, outermost dimension first
      CountElements:TPasLLMInt64; // Number of values
      DataType:TPasLLMTensorDataType; // F32, or the quantization type
      Source:TPasLLMNativeTensorSource; // Producer of the values, owned by the writer
      RawData:TPasLLMUInt8DynamicArray; // Bytes of a raw entry, used instead of a source
      RawDataTypeName:TPasLLMUTF8String; // safetensors data type of a raw entry
      DataSize:TPasLLMInt64; // Bytes in the file
     end;
     PPasLLMNativeTensorEntry=^TPasLLMNativeTensorEntry;

     TPasLLMNativeTensorEntries=array of TPasLLMNativeTensorEntry;

     TPasLLMNativeOffsets=array of TPasLLMInt64;

     // Reports the progress of writing, aIndex of aCount tensors
     TPasLLMNativeModelWriterOnProgress=procedure(const aIndex,aCount:TPasLLMInt32;const aName:TPasLLMUTF8String) of object;

     { TPasLLMNativeModelWriter }

     // Writes a model in the native format: a safetensors container with the configuration in the metadata,
     // quantized tensors as bytes tagged with their quantization type, the tokenizer at the end and all tensor data
     // aligned to 4 KiB for memory mapping
     TPasLLMNativeModelWriter=class
      private
       fMetaData:TPasJSONItemObject;
       fEntries:TPasLLMNativeTensorEntries;
       fCount:TPasLLMInt32;
       fOnProgress:TPasLLMNativeModelWriterOnProgress;
       function AddEntry(const aName:TPasLLMUTF8String):PPasLLMNativeTensorEntry;
      public
       constructor Create;
       destructor Destroy; override;
       class function DataTypeName(const aDataType:TPasLLMTensorDataType):TPasLLMUTF8String; static;
       // Bytes of a token of a tokenizer vocabulary: byte-level (GPT-2 style) tokens map their code points back to
       // bytes, other tokens turn the SentencePiece space into a space; null bytes become bell characters
       class function TokenBytes(const aToken:TPasLLMUTF8String;const aByteLevel:Boolean;const aEscapeZero:Boolean=true):TPasLLMUTF8String; static;
       procedure SetMetaData(const aKey,aValue:TPasLLMUTF8String);
       function GetMetaData(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMUTF8String=''):TPasLLMUTF8String;
       procedure AddTensor(const aName:TPasLLMUTF8String;const aSource:TPasLLMNativeTensorSource;const aShape:array of TPasLLMInt64;const aDataType:TPasLLMTensorDataType);
       procedure AddRawTensor(const aName,aDataTypeName:TPasLLMUTF8String;const aShape:array of TPasLLMInt64;const aData:Pointer;const aDataSize:TPasLLMInt64);
       procedure AddTokenizer(const aTokens:TPasLLMUTF8StringDynamicArray;const aScores:TPasLLMFloatDynamicArray);
       procedure SaveToStream(const aStream:TStream);
       procedure SaveToFile(const aFileName:TPasLLMUTF8String);
      public
       property Count:TPasLLMInt32 read fCount;
       property OnProgress:TPasLLMNativeModelWriterOnProgress read fOnProgress write fOnProgress;
     end;

// Q80 quantization exactly as tools/convert.py does it, so that converted files are byte for byte the same
procedure QuantizeQ80LikeConvertPy(const aValues:PPasLLMFloatArray;const aDestination:PPasLLMUInt8Array;const aCount:TPasLLMSizeInt);

// IEEE 754 single to half precision, rounded to nearest with ties to even
function ConvertSingleToHalfRoundToNearestEven(const aValue:TPasLLMFloat):TPasLLMUInt16;

implementation

const Alignment=4096;

// Byte of each code point of the byte-level encoding of GPT-2 style tokenizers, -1 for code points outside of it
type TGPT2ByteDecoder=array[0..511] of TPasLLMInt32;

function BuildGPT2ByteDecoder:TGPT2ByteDecoder;
var Index,Extra:TPasLLMInt32;
    Printable:array[0..255] of Boolean;
begin
 for Index:=0 to 511 do begin
  result[Index]:=-1;
 end;

 // Identify the bytes that the tokenizer maps directly to printable characters.
 for Index:=0 to 255 do begin
  Printable[Index]:=((Index>=ord('!')) and (Index<=ord('~'))) or
                    ((Index>=$a1) and (Index<=$ac)) or
                    ((Index>=$ae) and (Index<=$ff));
  if Printable[Index] then begin
   result[Index]:=Index;
  end;
 end;

 // Assign Unicode code points to the remaining byte values.
 Extra:=0;
 for Index:=0 to 255 do begin
  if not Printable[Index] then begin
   result[256+Extra]:=Index;
   inc(Extra);
  end;
 end;
end;

// Next code point of a UTF-8 string, advances aPosition, invalid bytes come back as they are
function NextCodePoint(const aString:TPasLLMUTF8String;var aPosition:TPasLLMSizeInt):TPasLLMUInt32;
var Lead:TPasLLMUInt32;
    CountContinuation,Index:TPasLLMInt32;
begin
 Lead:=TPasLLMUInt8(aString[aPosition]);
 inc(aPosition);
 if Lead<$80 then begin
  result:=Lead;
  exit;
 end else if (Lead and $e0)=$c0 then begin
  result:=Lead and $1f;
  CountContinuation:=1;
 end else if (Lead and $f0)=$e0 then begin
  result:=Lead and $0f;
  CountContinuation:=2;
 end else if (Lead and $f8)=$f0 then begin
  result:=Lead and $07;
  CountContinuation:=3;
 end else begin
  result:=Lead;
  exit;
 end;

 // Decode the expected UTF-8 continuation bytes.
 for Index:=1 to CountContinuation do begin
  if (aPosition<=length(aString)) and ((TPasLLMUInt8(aString[aPosition]) and $c0)=$80) then begin
   result:=(result shl 6) or (TPasLLMUInt32(TPasLLMUInt8(aString[aPosition])) and $3f);
   inc(aPosition);
  end else begin
   break;
  end;
 end;
end;

var GPT2ByteDecoder:TGPT2ByteDecoder;

function ConvertSingleToHalfRoundToNearestEven(const aValue:TPasLLMFloat):TPasLLMUInt16;
begin
 result:=PasLLM.Tensor.Float32ToHalfNearestEven(aValue);
end;

procedure QuantizeQ80LikeConvertPy(const aValues:PPasLLMFloatArray;const aDestination:PPasLLMUInt8Array;const aCount:TPasLLMSizeInt);
const GroupSize=32;
var GroupIndex,Index:TPasLLMSizeInt;
    Values:PPasLLMFloatArray;
    Destination:PPasLLMUInt8Array;
    MaximumValue,Scale,Quotient:TPasLLMFloat;
    Scale16:TPasLLMUInt16;
begin
 for GroupIndex:=0 to (aCount div GroupSize)-1 do begin
  Values:=@aValues^[GroupIndex*GroupSize];
  Destination:=@aDestination^[GroupIndex*(GroupSize+2)];

  // Scale from the largest magnitude, rounded to half precision before it is used
  MaximumValue:=0.0;
  for Index:=0 to GroupSize-1 do begin
   if abs(Values^[Index])>MaximumValue then begin
    MaximumValue:=abs(Values^[Index]);
   end;
  end;
  Scale:=MaximumValue/127.0;
  Scale16:=ConvertSingleToHalfRoundToNearestEven(Scale);
  Scale:=ConvertFloat16ToFloat32(Scale16);

  // Rounded to nearest even, out of range values wrap like the integer cast of torch
  for Index:=0 to GroupSize-1 do begin
   if Scale<>0.0 then begin
    Quotient:=Values^[Index]/Scale;
    Destination^[Index]:=TPasLLMUInt8(TPasLLMInt32(Round(Quotient)) and $ff);
   end else begin
    Destination^[Index]:=0;
   end;
  end;
  Destination^[GroupSize]:=TPasLLMUInt8(Scale16 and $ff);
  Destination^[GroupSize+1]:=TPasLLMUInt8(Scale16 shr 8);
 end;
end;

{ TPasLLMNativeTensorSource }

constructor TPasLLMNativeTensorSource.Create;
begin
 inherited Create;
end;

destructor TPasLLMNativeTensorSource.Destroy;
begin
 inherited Destroy;
end;

{ TPasLLMNativeModelWriter }

constructor TPasLLMNativeModelWriter.Create;
begin
 inherited Create;
 fMetaData:=TPasJSONItemObject.Create;
 fEntries:=nil;
 fCount:=0;
 fOnProgress:=nil;
end;

destructor TPasLLMNativeModelWriter.Destroy;
var Index:TPasLLMInt32;
begin
 for Index:=0 to fCount-1 do begin
  FreeAndNil(fEntries[Index].Source);
  fEntries[Index].RawData:=nil;
  fEntries[Index].Shape:=nil;
 end;
 fEntries:=nil;
 FreeAndNil(fMetaData);
 inherited Destroy;
end;

class function TPasLLMNativeModelWriter.DataTypeName(const aDataType:TPasLLMTensorDataType):TPasLLMUTF8String;
begin
 case aDataType of
  TPasLLMTensorDataType.F8_E5M2:begin
   result:='F8_E5M2';
  end;
  TPasLLMTensorDataType.F8_E4M3:begin
   result:='F8_E4M3';
  end;
  else begin
   result:=PasLLMTensorDataTypes[aDataType].Name;
  end;
 end;
end;

// An existing string entry is updated in place, since TPasJSONItemObject.Delete moves too many entries
class function TPasLLMNativeModelWriter.TokenBytes(const aToken:TPasLLMUTF8String;const aByteLevel:Boolean;const aEscapeZero:Boolean):TPasLLMUTF8String;
var Position,Count:TPasLLMSizeInt;
    CodePoint:TPasLLMUInt32;
    ByteValue:TPasLLMInt32;
begin

 // The bytes go into the string by index: appending a character to a UTF8String converts it through the ANSI code
 // page under Delphi. Each code point or byte of the token gives at most one byte.
 result:='';
 SetLength(result,length(aToken));
 Count:=0;
 Position:=1;
 if aByteLevel then begin
  while Position<=length(aToken) do begin
   CodePoint:=NextCodePoint(aToken,Position);
   if CodePoint<=511 then begin
    ByteValue:=GPT2ByteDecoder[CodePoint];
   end else begin
    ByteValue:=-1;
   end;
   if ByteValue<0 then begin
    ByteValue:=0;
   end;
   inc(Count);
   result[Count]:=TPasLLMRawByteChar(ByteValue);
  end;
 end else begin
  while Position<=length(aToken) do begin
   if ((Position+2)<=length(aToken)) and (aToken[Position]=#$e2) and (aToken[Position+1]=#$96) and (aToken[Position+2]=#$81) then begin
    inc(Count);
    result[Count]:=' ';
    inc(Position,3);
   end else begin
    inc(Count);
    result[Count]:=aToken[Position];
    inc(Position);
   end;
  end;
 end;
 SetLength(result,Count);

 // Escape embedded zero bytes in the native token representation.
 if not aEscapeZero then begin
  exit;
 end;

 for Position:=1 to length(result) do begin
  if result[Position]=#0 then begin
   result[Position]:=#7;
  end;
 end;
end;

procedure TPasLLMNativeModelWriter.SetMetaData(const aKey,aValue:TPasLLMUTF8String);
var Item:TPasJSONItem;
begin
 Item:=fMetaData.Properties[aKey];
 if assigned(Item) and (Item is TPasJSONItemString) then begin
  TPasJSONItemString(Item).Value:=aValue;
 end else begin
  fMetaData.Add(aKey,TPasJSONItemString.Create(aValue));
 end;
end;

function TPasLLMNativeModelWriter.GetMetaData(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 result:=TPasJSON.GetString(fMetaData.Properties[aKey],aDefault);
end;

function TPasLLMNativeModelWriter.AddEntry(const aName:TPasLLMUTF8String):PPasLLMNativeTensorEntry;
begin
 if length(fEntries)<=fCount then begin
  SetLength(fEntries,(fCount*2)+64);
 end;
 result:=@fEntries[fCount];
 inc(fCount);
 result^.Name:=aName;
 result^.Shape:=nil;
 result^.CountElements:=0;
 result^.DataType:=TPasLLMTensorDataType.F32;
 result^.Source:=nil;
 result^.RawData:=nil;
 result^.RawDataTypeName:='';
 result^.DataSize:=0;
end;

procedure TPasLLMNativeModelWriter.AddTensor(const aName:TPasLLMUTF8String;const aSource:TPasLLMNativeTensorSource;const aShape:array of TPasLLMInt64;const aDataType:TPasLLMTensorDataType);
var Entry:PPasLLMNativeTensorEntry;
    Index:TPasLLMInt32;
    DataTypeData:PPasLLMDataTypeData;
begin
 Entry:=AddEntry(aName);
 Entry^.Source:=aSource;
 Entry^.DataType:=aDataType;
 SetLength(Entry^.Shape,length(aShape));
 Entry^.CountElements:=1;
 for Index:=0 to length(aShape)-1 do begin
  Entry^.Shape[Index]:=aShape[Index];
  Entry^.CountElements:=Entry^.CountElements*aShape[Index];
 end;

 // Derive the native storage requirements from the tensor type.
 DataTypeData:=@PasLLMTensorDataTypes[aDataType];
 if (DataTypeData^.GroupSize<1) or ((Entry^.CountElements mod DataTypeData^.GroupSize)<>0) then begin
  raise EPasLLMLoader.Create('Tensor "'+aName+'" does not fill whole groups of '+DataTypeName(aDataType));
 end;
 Entry^.DataSize:=(Entry^.CountElements div DataTypeData^.GroupSize)*DataTypeData^.GroupBytes;
end;

procedure TPasLLMNativeModelWriter.AddRawTensor(const aName,aDataTypeName:TPasLLMUTF8String;const aShape:array of TPasLLMInt64;const aData:Pointer;const aDataSize:TPasLLMInt64);
var Entry:PPasLLMNativeTensorEntry;
    Index:TPasLLMInt32;
begin
 Entry:=AddEntry(aName);
 Entry^.RawDataTypeName:=aDataTypeName;
 SetLength(Entry^.Shape,length(aShape));
 Entry^.CountElements:=1;
 for Index:=0 to length(aShape)-1 do begin
  Entry^.Shape[Index]:=aShape[Index];
  Entry^.CountElements:=Entry^.CountElements*aShape[Index];
 end;
 SetLength(Entry^.RawData,aDataSize);
 if aDataSize>0 then begin
  Move(aData^,Entry^.RawData[0],aDataSize);
 end;
 Entry^.DataSize:=aDataSize;
end;

// Tokens as a 32-bit little endian length followed by the bytes of each token, and one score per token
procedure TPasLLMNativeModelWriter.AddTokenizer(const aTokens:TPasLLMUTF8StringDynamicArray;const aScores:TPasLLMFloatDynamicArray);
var Index:TPasLLMInt32;
    Size,Offset:TPasLLMInt64;
    TokenLength:TPasLLMUInt32;
    Data:TPasLLMUInt8DynamicArray;
begin
 Size:=0;
 for Index:=0 to length(aTokens)-1 do begin
  inc(Size,SizeOf(TPasLLMUInt32)+length(aTokens[Index]));
 end;
 Data:=nil;
 try
  SetLength(Data,Size);
  Offset:=0;
  for Index:=0 to length(aTokens)-1 do begin
   TokenLength:=length(aTokens[Index]);
   Move(TokenLength,Data[Offset],SizeOf(TPasLLMUInt32));
   inc(Offset,SizeOf(TPasLLMUInt32));
   if TokenLength>0 then begin
    Move(aTokens[Index][1],Data[Offset],TokenLength);
    inc(Offset,TokenLength);
   end;
  end;
  AddRawTensor('tokenizer.tokens','U8',[Size],@Data[0],Size);
 finally
  Data:=nil;
 end;
 AddRawTensor('tokenizer.scores','F32',[length(aScores)],@aScores[0],length(aScores)*SizeOf(TPasLLMFloat));
end;

procedure TPasLLMNativeModelWriter.SaveToStream(const aStream:TStream);
var Header,EntryText:TPasLLMUTF8String;
    Index,FieldIndex,DimensionIndex:TPasLLMInt32;
    Offset,HeaderSize,StartPosition,Padding:TPasLLMInt64;
    Offsets:TPasLLMNativeOffsets;
    Entry:PPasLLMNativeTensorEntry;
    Values:TPasLLMFloatDynamicArray;
    Quantized:TPasLLMTensor;
    Zeros:TPasLLMUInt8DynamicArray;
begin

 // Header with offsets aligned to 4 KiB after every tensor
 Offsets:=nil;
 SetLength(Offsets,fCount);
 Header:='{"__metadata__":{';
 for FieldIndex:=0 to fMetaData.Count-1 do begin
  if FieldIndex>0 then begin
   Header:=Header+',';
  end;
  Header:=Header+TPasLLMSafeTensors.QuoteJSONString(fMetaData.Keys[FieldIndex])+':'+
          TPasLLMSafeTensors.QuoteJSONString(TPasJSON.GetString(fMetaData.Values[FieldIndex],''));
 end;
 Header:=Header+'}';
 Offset:=0;
 for Index:=0 to fCount-1 do begin
  Entry:=@fEntries[Index];
  Offsets[Index]:=Offset;
  if length(Entry^.RawDataTypeName)>0 then begin
   EntryText:=TPasLLMSafeTensors.QuoteJSONString(Entry^.Name)+':{"dtype":'+TPasLLMSafeTensors.QuoteJSONString(Entry^.RawDataTypeName)+',"shape":[';
   for DimensionIndex:=0 to length(Entry^.Shape)-1 do begin
    if DimensionIndex>0 then begin
     EntryText:=EntryText+',';
    end;
    EntryText:=EntryText+IntToStr(Entry^.Shape[DimensionIndex]);
   end;
   EntryText:=EntryText+'],"data_offsets":['+IntToStr(Offset)+','+IntToStr(Offset+Entry^.DataSize)+']}';
  end else if Entry^.DataType=TPasLLMTensorDataType.F32 then begin
   EntryText:=TPasLLMSafeTensors.QuoteJSONString(Entry^.Name)+':{"dtype":"F32","shape":[';
   for DimensionIndex:=0 to length(Entry^.Shape)-1 do begin
    if DimensionIndex>0 then begin
     EntryText:=EntryText+',';
    end;
    EntryText:=EntryText+IntToStr(Entry^.Shape[DimensionIndex]);
   end;
   EntryText:=EntryText+'],"data_offsets":['+IntToStr(Offset)+','+IntToStr(Offset+Entry^.DataSize)+']}';
  end else begin
   EntryText:=TPasLLMSafeTensors.QuoteJSONString(Entry^.Name)+':{"dtype":"U8","shape":['+IntToStr(Entry^.DataSize)+'],'+
           '"data_offsets":['+IntToStr(Offset)+','+IntToStr(Offset+Entry^.DataSize)+'],'+
           '"qtype":'+TPasLLMSafeTensors.QuoteJSONString(DataTypeName(Entry^.DataType))+'}';
  end;
  Header:=Header+','+EntryText;
  inc(Offset,Entry^.DataSize);
  if (Offset mod Alignment)<>0 then begin
   inc(Offset,Alignment-(Offset mod Alignment));
  end;
 end;
 Header:=Header+'}';

 // The header is padded with spaces so that the data starts on a 4 KiB boundary
 while ((length(Header)+8) mod Alignment)<>0 do begin
  Header:=Header+' ';
 end;

 // Write the aligned header length and bytes to the output stream.
 HeaderSize:=length(Header);
 aStream.WriteBuffer(HeaderSize,SizeOf(TPasLLMInt64));
 aStream.WriteBuffer(Header[1],HeaderSize);
 StartPosition:=aStream.Position;

 // Tensor data, produced and quantized one tensor at a time
 Zeros:=nil;
 SetLength(Zeros,Alignment);
 FillChar(Zeros[0],Alignment,#0);
 Values:=nil;
 try
  for Index:=0 to fCount-1 do begin
   Entry:=@fEntries[Index];
   if assigned(fOnProgress) then begin
    fOnProgress(Index,fCount,Entry^.Name);
   end;
   Padding:=(StartPosition+Offsets[Index])-aStream.Position;
   while Padding>0 do begin
    if Padding>Alignment then begin
     aStream.WriteBuffer(Zeros[0],Alignment);
     dec(Padding,Alignment);
    end else begin
     aStream.WriteBuffer(Zeros[0],Padding);
     Padding:=0;
    end;
   end;
   if length(Entry^.RawDataTypeName)>0 then begin
    if Entry^.DataSize>0 then begin
     aStream.WriteBuffer(Entry^.RawData[0],Entry^.DataSize);
    end;
   end else begin
    Values:=nil;
    Entry^.Source.Produce(Values);
    if length(Values)<>Entry^.CountElements then begin
     raise EPasLLMLoader.Create('Tensor "'+Entry^.Name+'" produced '+IntToStr(length(Values))+' values instead of '+IntToStr(Entry^.CountElements));
    end;
    if Entry^.DataType=TPasLLMTensorDataType.F32 then begin
     aStream.WriteBuffer(Values[0],Entry^.DataSize);
    end else if Entry^.DataType=TPasLLMTensorDataType.Q80 then begin
     Quantized:=TPasLLMTensor.Create(Entry^.CountElements,Entry^.DataType);
     try
      QuantizeQ80LikeConvertPy(@Values[0],Quantized.Values,Entry^.CountElements);
      aStream.WriteBuffer(Quantized.Values^,Entry^.DataSize);
     finally
      FreeAndNil(Quantized);
     end;
    end else begin
     Quantized:=TPasLLMTensor.Create(Entry^.CountElements,Entry^.DataType);
     try
      Quantized.Quantize(@Values[0],Entry^.CountElements);
      aStream.WriteBuffer(Quantized.Values^,Entry^.DataSize);
     finally
      FreeAndNil(Quantized);
     end;
    end;
    Values:=nil;
    FreeAndNil(Entry^.Source);
   end;
  end;
 finally
  Values:=nil;
  Zeros:=nil;
 end;

end;

procedure TPasLLMNativeModelWriter.SaveToFile(const aFileName:TPasLLMUTF8String);
var Stream:TFileStream;
begin
 Stream:=TFileStream.Create(String(aFileName),fmCreate);
 try
  SaveToStream(Stream);
 finally
  FreeAndNil(Stream);
 end;
end;

initialization

 // Fixed table of the byte-level token encoding
 GPT2ByteDecoder:=BuildGPT2ByteDecoder;

end.
