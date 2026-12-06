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
unit PasLLM.SafeTensors;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     PasJSON,
     PasLLM.Types;

type EPasLLMSafeTensors=class(Exception);

     TPasLLMSafeTensorsDataType=
      (
       Unknown,
       Bool,
       U8,
       I8,
       F8_E5M2,
       F8_E4M3,
       I16,
       U16,
       F16,
       BF16,
       I32,
       U32,
       F32,
       F64,
       I64,
       U64
      );

     TPasLLMSafeTensorsShape=array of TPasLLMInt64;

     TPasLLMSafeTensors=class;

     { TPasLLMSafeTensorsTensor }
     TPasLLMSafeTensorsTensor=class
      private
       fSafeTensors:TPasLLMSafeTensors; // Container this tensor belongs to
       fName:TPasLLMUTF8String; // Name of the tensor
       fDataType:TPasLLMSafeTensorsDataType; // Data type, Unknown for names outside the standard set
       fDataTypeName:TPasLLMUTF8String; // Data type name as stored in the header
       fShape:TPasLLMSafeTensorsShape; // Shape, outermost dimension first
       fDataOffset:TPasLLMInt64; // Offset of the data relative to the start of the data section
       fDataSize:TPasLLMInt64; // Size of the data in bytes
       fExtraFields:TPasJSONItemObject; // Additional header fields beyond the standard ones, such as qtype
       fOwnedData:TPasLLMUInt8DynamicArray; // Data of a tensor added for writing
      public
       constructor Create(const aSafeTensors:TPasLLMSafeTensors); reintroduce;
       destructor Destroy; override;
       function CountElements:TPasLLMInt64;
       function GetExtraString(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMUTF8String=''):TPasLLMUTF8String;
       procedure SetExtraString(const aKey,aValue:TPasLLMUTF8String);
       procedure ReadData(const aDestination:Pointer);
       // Reads aCount elements from element aFirst on in their stored format.
       procedure ReadRawData(const aFirst,aCount:TPasLLMInt64;const aDestination:Pointer);
       // A read-only view valid until the checkpoint closes, or nil for streamed tensors.
       function MappedData:pointer;
       function ReadAsFloats:TPasLLMFloatDynamicArray; overload;
       function ReadAsFloats(const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray; overload;
      public
       property SafeTensors:TPasLLMSafeTensors read fSafeTensors;
       property Name:TPasLLMUTF8String read fName;
       property DataType:TPasLLMSafeTensorsDataType read fDataType;
       property DataTypeName:TPasLLMUTF8String read fDataTypeName;
       property Shape:TPasLLMSafeTensorsShape read fShape;
       property DataOffset:TPasLLMInt64 read fDataOffset;
       property DataSize:TPasLLMInt64 read fDataSize;
       property ExtraFields:TPasJSONItemObject read fExtraFields;
     end;

     TPasLLMSafeTensorsTensors=array of TPasLLMSafeTensorsTensor;

     { TPasLLMSafeTensors }
     TPasLLMSafeTensors=class
      private
       fFileName:TPasLLMUTF8String; // File name, if loaded from a file
       fStream:TStream; // Stream the tensor data is read from
       fOwnsStream:Boolean; // True if the stream is freed together with the container
       fMappedFile:pointer;
       fMappedSize:TPasLLMSizeInt;
       fDataStart:TPasLLMInt64; // Position of the data section in the stream
       fMetaData:TPasJSONItemObject; // The __metadata__ object, never nil
       fTensors:TPasLLMSafeTensorsTensors; // Tensors in header order
       fCount:TPasLLMInt32; // Number of tensors
       function AddTensorEntry:TPasLLMSafeTensorsTensor;
       function GetTensor(const aIndex:TPasLLMInt32):TPasLLMSafeTensorsTensor;
       procedure ReadStreamData(const aPosition,aSize:TPasLLMInt64;const aDestination:Pointer);
      public
       constructor Create;
       destructor Destroy; override;
       class function DataTypeFromString(const aName:TPasLLMUTF8String):TPasLLMSafeTensorsDataType; static;
       class function DataTypeToString(const aDataType:TPasLLMSafeTensorsDataType):TPasLLMUTF8String; static;
       class function DataTypeSize(const aDataType:TPasLLMSafeTensorsDataType):TPasLLMInt32; static;
       class function QuoteJSONString(const aString:TPasLLMUTF8String):TPasLLMUTF8String; static;
       procedure Clear;
       procedure LoadFromStream(const aStream:TStream;const aOwnsStream:Boolean);
       procedure LoadFromFile(const aFileName:TPasLLMUTF8String);
       procedure SaveToStream(const aStream:TStream);
       procedure SaveToFile(const aFileName:TPasLLMUTF8String);
       function IndexOf(const aName:TPasLLMUTF8String):TPasLLMInt32;
       function Find(const aName:TPasLLMUTF8String):TPasLLMSafeTensorsTensor;
       function AddTensor(const aName:TPasLLMUTF8String;const aDataType:TPasLLMSafeTensorsDataType;const aShape:array of TPasLLMInt64;const aData:Pointer;const aDataSize:TPasLLMInt64):TPasLLMSafeTensorsTensor;
       function GetMetaData(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMUTF8String=''):TPasLLMUTF8String;
       procedure SetMetaData(const aKey,aValue:TPasLLMUTF8String);
      public
       property FileName:TPasLLMUTF8String read fFileName;
       property DataStart:TPasLLMInt64 read fDataStart;
       property MetaData:TPasJSONItemObject read fMetaData;
       property Count:TPasLLMInt32 read fCount;
       property Tensors[const aIndex:TPasLLMInt32]:TPasLLMSafeTensorsTensor read GetTensor; default;
     end;

     // A checkpoint may store its tensors in one file or distribute them using a Hugging Face weight map.
     TPasLLMSafeTensorsCheckpoint=class
      private
       fFiles:TStringList;
       fEntries:TStringList;
       function OpenFile(const aPath:string):TPasLLMSafeTensors;
      public
       constructor Create(const aPath:string);
       destructor Destroy; override;
       // Call before sharing a checkpoint. Callers can still stream every shard if mapping is unavailable.
       function MapReadOnly:boolean;
       function Find(const aName:string):TPasLLMSafeTensorsTensor;
     end;

implementation

uses {$if defined(fpc) and defined(unix) and (sizeof(pointer)=8)}BaseUnix,{$ifend}Math;

const DataTypeNames:array[TPasLLMSafeTensorsDataType] of TPasLLMUTF8String=
       (
        '',
        'BOOL',
        'U8',
        'I8',
        'F8_E5M2',
        'F8_E4M3',
        'I16',
        'U16',
        'F16',
        'BF16',
        'I32',
        'U32',
        'F32',
        'F64',
        'I64',
        'U64'
       );

      DataTypeSizes:array[TPasLLMSafeTensorsDataType] of TPasLLMInt32=
       (
        0,
        1,
        1,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        4,
        4,
        4,
        8,
        8,
        8
       );

      // Upper bound for a single stream read, since TStream.ReadBuffer takes a 32-bit count
      MaximumReadChunkSize=TPasLLMInt64(1) shl 30;

// Converts an IEEE 754 half precision value into single precision, exact for all inputs including subnormals
function ConvertHalfToSingle(const aValue:TPasLLMUInt16):TPasLLMFloat;
var Sign,Exponent,Mantissa,Bits:TPasLLMUInt32;
begin
 Sign:=(TPasLLMUInt32(aValue) shr 15) and 1;
 Exponent:=(TPasLLMUInt32(aValue) shr 10) and $1f;
 Mantissa:=TPasLLMUInt32(aValue) and $3ff;
 if Exponent=0 then begin
  if Mantissa=0 then begin
   Bits:=Sign shl 31;
  end else begin
   // Subnormal: shift the mantissa up until the implicit bit appears
   Exponent:=(127-15)+1;
   while (Mantissa and $400)=0 do begin
    Mantissa:=Mantissa shl 1;
    dec(Exponent);
   end;
   Mantissa:=Mantissa and $3ff;
   Bits:=((Sign shl 31) or (Exponent shl 23)) or (Mantissa shl 13);
  end;
 end else if Exponent=31 then begin
  Bits:=((Sign shl 31) or TPasLLMUInt32($7f800000)) or (Mantissa shl 13);
 end else begin
  Bits:=((Sign shl 31) or ((Exponent+(127-15)) shl 23)) or (Mantissa shl 13);
 end;
 result:=PPasLLMFloat(Pointer(@Bits))^;
end;

{ TPasLLMSafeTensorsTensor }

constructor TPasLLMSafeTensorsTensor.Create(const aSafeTensors:TPasLLMSafeTensors);
begin
 inherited Create;
 fSafeTensors:=aSafeTensors;
 fName:='';
 fDataType:=TPasLLMSafeTensorsDataType.Unknown;
 fDataTypeName:='';
 fShape:=nil;
 fDataOffset:=0;
 fDataSize:=0;
 fExtraFields:=TPasJSONItemObject.Create;
 fOwnedData:=nil;
end;

destructor TPasLLMSafeTensorsTensor.Destroy;
begin
 FreeAndNil(fExtraFields);
 fShape:=nil;
 fOwnedData:=nil;
 inherited Destroy;
end;

function TPasLLMSafeTensorsTensor.CountElements:TPasLLMInt64;
var Index:TPasLLMInt32;
begin
 result:=1;
 for Index:=0 to length(fShape)-1 do begin
  if fShape[Index]<0 then begin
   raise EPasLLMSafeTensors.Create('Negative dimension in tensor "'+fName+'"');
  end;
  if fShape[Index]=0 then begin
   result:=0;
  end;
 end;
 if result=0 then begin
  exit;
 end;

 // Multiply the extents while checking the element count for overflow.
 for Index:=0 to length(fShape)-1 do begin
  if result>(High(TPasLLMInt64) div fShape[Index]) then begin
   raise EPasLLMSafeTensors.Create('Element count exceeds Int64 in tensor "'+fName+'"');
  end;
  result:=result*fShape[Index];
 end;
end;

function TPasLLMSafeTensorsTensor.GetExtraString(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 result:=TPasJSON.GetString(fExtraFields.Properties[aKey],aDefault);
end;

// An existing string entry is updated in place, since TPasJSONItemObject.Delete moves too many entries
procedure TPasLLMSafeTensorsTensor.SetExtraString(const aKey,aValue:TPasLLMUTF8String);
var Item:TPasJSONItem;
begin
 Item:=fExtraFields.Properties[aKey];
 if assigned(Item) and (Item is TPasJSONItemString) then begin
  TPasJSONItemString(Item).Value:=aValue;
 end else begin
  fExtraFields.Add(aKey,TPasJSONItemString.Create(aValue));
 end;
end;

procedure TPasLLMSafeTensorsTensor.ReadData(const aDestination:Pointer);
begin
 if fDataSize>0 then begin
  if length(fOwnedData)>0 then begin
   Move(fOwnedData[0],aDestination^,fDataSize);
  end else begin
   fSafeTensors.ReadStreamData(fSafeTensors.fDataStart+fDataOffset,fDataSize,aDestination);
  end;
 end;
end;

function TPasLLMSafeTensorsTensor.MappedData:pointer;
var Start:TPasLLMInt64;
begin

 result:=nil;
 if (not assigned(fSafeTensors.fMappedFile)) or (fDataSize<=0) or (fDataOffset<0) or
    (fDataOffset>(fSafeTensors.fMappedSize-fSafeTensors.fDataStart)) then begin
  exit;
 end;

 Start:=fSafeTensors.fDataStart+fDataOffset;
 if fDataSize<=(fSafeTensors.fMappedSize-Start) then begin
  result:=pointer(TPasLLMPtrUInt(fSafeTensors.fMappedFile)+TPasLLMPtrUInt(Start));
 end;

end;

procedure TPasLLMSafeTensorsTensor.ReadRawData(const aFirst,aCount:TPasLLMInt64;const aDestination:Pointer);
var Elements,Offset,Size:TPasLLMInt64;
    ElementSize:TPasLLMSizeInt;
begin

 Elements:=CountElements;
 ElementSize:=DataTypeSizes[fDataType];
 if (ElementSize=0) or (fDataSize<>(Elements*ElementSize)) or
    (((aFirst<0) or (aCount<0)) or ((aFirst>Elements) or (aCount>(Elements-aFirst)))) then begin
  raise EPasLLMSafeTensors.Create('Invalid tensor slice for '+fName);
 end;

 // The slice lies either in the owned copy or in the stream of the container.
 Offset:=aFirst*ElementSize;
 Size:=aCount*ElementSize;
 if Size>0 then begin
  if length(fOwnedData)>0 then begin
   Move(fOwnedData[Offset],aDestination^,Size);
  end else begin
   fSafeTensors.ReadStreamData((fSafeTensors.fDataStart+fDataOffset)+Offset,Size,aDestination);
  end;
 end;

end;

function TPasLLMSafeTensorsTensor.ReadAsFloats:TPasLLMFloatDynamicArray;
begin
 result:=ReadAsFloats(0,CountElements);
end;

function TPasLLMSafeTensorsTensor.ReadAsFloats(const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray;
var Elements:TPasLLMInt64;
    Count,Index,ElementSize:TPasLLMSizeInt;
    Raw:TPasLLMUInt8DynamicArray;
    Source:Pointer;

 procedure ReadRange(const aTarget:pointer);
 var Offset:TPasLLMInt64;
 begin
  Offset:=aFirst*ElementSize;
  if length(fOwnedData)>0 then begin
   Move(fOwnedData[Offset],aTarget^,Count*ElementSize);
  end else begin
   fSafeTensors.ReadStreamData((fSafeTensors.fDataStart+fDataOffset)+Offset,Count*ElementSize,aTarget);
  end;
 end;

begin

 result:=nil;

 Elements:=CountElements;
 ElementSize:=DataTypeSizes[fDataType];
 if (ElementSize=0) or (fDataSize<0) or ((fDataSize div ElementSize)<>Elements) or ((fDataSize mod ElementSize)<>0) then begin
  raise EPasLLMSafeTensors.Create('Tensor "'+fName+'" with data type "'+fDataTypeName+'" cannot be read as floats');
 end;
 if (aFirst<0) or (aCount<0) or (aFirst>Elements) or (aCount>Elements-aFirst) then begin
  raise EPasLLMSafeTensors.Create('Invalid tensor slice for '+fName);
 end;
 if (aCount>(High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat))) or (aCount>(High(TPasLLMSizeInt) div ElementSize)) then begin
  raise EPasLLMSafeTensors.Create('Tensor "'+fName+'" exceeds the addressable array size');
 end;

 // Allocate a native-length array for the converted tensor.
 Count:=TPasLLMSizeInt(aCount);
 SetLength(result,Count);
 if Count=0 then begin
  exit;
 end;

 // Fast path for single precision data
 if fDataType=TPasLLMSafeTensorsDataType.F32 then begin
  ReadRange(@result[0]);
  exit;
 end;

 // Read the raw data, then widen or narrow it element by element
 Raw:=nil;
 try
  SetLength(Raw,Count*ElementSize);
  ReadRange(@Raw[0]);
  Source:=@Raw[0];
  for Index:=0 to Count-1 do begin
   case fDataType of
    TPasLLMSafeTensorsDataType.Bool,
    TPasLLMSafeTensorsDataType.U8:begin
     result[Index]:=PPasLLMUInt8Array(Source)^[Index];
    end;
    TPasLLMSafeTensorsDataType.I8:begin
     result[Index]:=PPasLLMInt8Array(Source)^[Index];
    end;
    TPasLLMSafeTensorsDataType.I16:begin
     result[Index]:=PPasLLMInt16(Pointer(@PPasLLMUInt16Array(Source)^[Index]))^;
    end;
    TPasLLMSafeTensorsDataType.U16:begin
     result[Index]:=PPasLLMUInt16Array(Source)^[Index];
    end;
    TPasLLMSafeTensorsDataType.F16:begin
     result[Index]:=ConvertHalfToSingle(PPasLLMUInt16Array(Source)^[Index]);
    end;
    TPasLLMSafeTensorsDataType.BF16:begin
     PPasLLMUInt32(Pointer(@result[Index]))^:=TPasLLMUInt32(PPasLLMUInt16Array(Source)^[Index]) shl 16;
    end;
    TPasLLMSafeTensorsDataType.F8_E4M3:begin

     // E4M3FN retains finite values through exponent 15 and reserves the last mantissa for NaN.
     if (Raw[Index] and $7f)=$7f then begin
      result[Index]:=NaN;
     end else if (Raw[Index] and $78)=0 then begin
      result[Index]:=(Raw[Index] and 7)/512.0;
     end else begin
      result[Index]:=Ldexp(TPasLLMDouble(8+(Raw[Index] and 7)),((Raw[Index] shr 3) and 15)-10);
     end;

     if (Raw[Index] and $80)<>0 then begin
      result[Index]:=-result[Index];
     end;

    end;
    TPasLLMSafeTensorsDataType.I32:begin
     result[Index]:=PPasLLMInt32Array(Source)^[Index];
    end;
    TPasLLMSafeTensorsDataType.U32:begin
     result[Index]:=PPasLLMUInt32Array(Source)^[Index];
    end;
    TPasLLMSafeTensorsDataType.F64:begin
     result[Index]:=PPasLLMDouble(Pointer(@PPasLLMUInt64Array(Source)^[Index]))^;
    end;
    TPasLLMSafeTensorsDataType.I64:begin
     result[Index]:=PPasLLMInt64(Pointer(@PPasLLMUInt64Array(Source)^[Index]))^;
    end;
    TPasLLMSafeTensorsDataType.U64:begin
     result[Index]:=PPasLLMUInt64Array(Source)^[Index];
    end;
    else begin
     raise EPasLLMSafeTensors.Create('Tensor "'+fName+'" with data type "'+fDataTypeName+'" cannot be read as floats');
    end;
   end;
  end;
 finally
  Raw:=nil;
 end;

end;

{ TPasLLMSafeTensors }

{ TPasLLMSafeTensorsCheckpoint }

function TPasLLMSafeTensorsCheckpoint.OpenFile(const aPath:string):TPasLLMSafeTensors;
var Index:Integer;
begin
 if fFiles.Find(aPath,Index) then begin
  result:=TPasLLMSafeTensors(fFiles.Objects[Index]);
  exit;
 end;

 result:=TPasLLMSafeTensors.Create;
 fFiles.AddObject(aPath,result);
 result.LoadFromFile(aPath);
end;

constructor TPasLLMSafeTensorsCheckpoint.Create(const aPath:string);
var Stream:TFileStream;
    Root:TPasJSONItem;
    Map:TPasJSONItemObject;
    Index:TPasLLMSizeInt;
    FileName,Key,Shard:string;
    Tensor:TPasLLMSafeTensorsTensor;
begin
 inherited Create;
 fFiles:=TStringList.Create;
 fFiles.CaseSensitive:=true;
 fFiles.Sorted:=true;
 fFiles.OwnsObjects:=true;

 FileName:=aPath;
 if DirectoryExists(FileName) then begin
  FileName:=IncludeTrailingPathDelimiter(FileName)+'model.safetensors';
  if not FileExists(FileName) then begin
   FileName:=FileName+'.index.json';
  end;
 end;
 if not SameText(ExtractFileExt(FileName),'.json') then begin
  OpenFile(FileName);
  exit;
 end;

 // Resolve each entry through its declared shard while reading only the file headers.
 fEntries:=TStringList.Create;
 fEntries.CaseSensitive:=true;
 fEntries.Sorted:=true;
 fEntries.Duplicates:=dupError;
 Stream:=TFileStream.Create(FileName,fmOpenRead or fmShareDenyWrite);
 try
  Root:=TPasJSON.Parse(Stream,[],TPasJSONEncoding.UTF8);
  try
   Map:=(Root as TPasJSONItemObject).Properties['weight_map'] as TPasJSONItemObject;
   if (not assigned(Map)) or (Map.Count=0) then begin
    raise EPasLLMSafeTensors.Create('Missing checkpoint weight map');
   end;
   for Index:=0 to Map.Count-1 do begin
    Key:=Map.Keys[Index];
    Shard:=TPasJSON.GetString(Map.Values[Index]);
    if (Shard='') or (ExtractFileName(Shard)<>Shard) then begin
     raise EPasLLMSafeTensors.Create('Invalid checkpoint shard for '+Key);
    end;
    Tensor:=OpenFile(ExtractFilePath(FileName)+Shard).Find(Key);
    if not assigned(Tensor) then begin
     raise EPasLLMSafeTensors.Create('Missing '+Key+' in '+Shard);
    end;
    fEntries.AddObject(Key,Tensor);
   end;
  finally
   Root.Free;
  end;
 finally
  Stream.Free;
 end;
end;

destructor TPasLLMSafeTensorsCheckpoint.Destroy;
begin
 FreeAndNil(fEntries);
 FreeAndNil(fFiles);
 inherited Destroy;
end;

function TPasLLMSafeTensorsCheckpoint.MapReadOnly:boolean;
{$if defined(fpc) and defined(unix) and (sizeof(pointer)=8)}
var Index:TPasLLMInt32;
    Shard:TPasLLMSafeTensors;
    Data:pointer;
{$ifend}
begin
 {$if defined(fpc) and defined(unix) and (sizeof(pointer)=8)}
 result:=true;
 for Index:=0 to fFiles.Count-1 do begin
  Shard:=TPasLLMSafeTensors(fFiles.Objects[Index]);
  if assigned(Shard.fMappedFile) then begin
   continue;
  end;
  if not (Shard.fStream is TFileStream) then begin
   result:=false;
   continue;
  end;

  Shard.fMappedSize:=Shard.fStream.Size;
  Data:=fpmmap(nil,Shard.fMappedSize,PROT_READ,MAP_PRIVATE,TFileStream(Shard.fStream).Handle,0);
  if Data=MAP_FAILED then begin
   result:=false;
  end else begin
   Shard.fMappedFile:=Data;
  end;
 end;
 {$else}
 result:=false;
 {$ifend}
end;

function TPasLLMSafeTensorsCheckpoint.Find(const aName:string):TPasLLMSafeTensorsTensor;
var Index:Integer;
begin
 if not assigned(fEntries) then begin
  result:=TPasLLMSafeTensors(fFiles.Objects[0]).Find(aName);
 end else if fEntries.Find(aName,Index) then begin
  result:=TPasLLMSafeTensorsTensor(fEntries.Objects[Index]);
 end else begin
  result:=nil;
 end;
end;

constructor TPasLLMSafeTensors.Create;
begin
 inherited Create;
 fFileName:='';
 fStream:=nil;
 fOwnsStream:=false;
 fDataStart:=0;
 fMetaData:=TPasJSONItemObject.Create;
 fTensors:=nil;
 fCount:=0;
end;

destructor TPasLLMSafeTensors.Destroy;
begin
 Clear;
 FreeAndNil(fMetaData);
 inherited Destroy;
end;

class function TPasLLMSafeTensors.DataTypeFromString(const aName:TPasLLMUTF8String):TPasLLMSafeTensorsDataType;
var DataType:TPasLLMSafeTensorsDataType;
begin
 result:=TPasLLMSafeTensorsDataType.Unknown;
 for DataType:=Succ(Low(TPasLLMSafeTensorsDataType)) to High(TPasLLMSafeTensorsDataType) do begin
  if DataTypeNames[DataType]=aName then begin
   result:=DataType;
   break;
  end;
 end;
end;

class function TPasLLMSafeTensors.DataTypeToString(const aDataType:TPasLLMSafeTensorsDataType):TPasLLMUTF8String;
begin
 result:=DataTypeNames[aDataType];
end;

class function TPasLLMSafeTensors.DataTypeSize(const aDataType:TPasLLMSafeTensorsDataType):TPasLLMInt32;
begin
 result:=DataTypeSizes[aDataType];
end;

class function TPasLLMSafeTensors.QuoteJSONString(const aString:TPasLLMUTF8String):TPasLLMUTF8String;
const HexDigits:array[0..15] of TPasLLMRawByteChar='0123456789abcdef';
var Index:TPasLLMSizeInt;
    Character:TPasLLMRawByteChar;
begin
 result:='"';
 for Index:=1 to length(aString) do begin
  Character:=aString[Index];
  case Character of
   '"':begin
    result:=result+'\"';
   end;
   '\':begin
    result:=result+'\\';
   end;
   #10:begin
    result:=result+'\n';
   end;
   #13:begin
    result:=result+'\r';
   end;
   #9:begin
    result:=result+'\t';
   end;
   #0..#8,#11,#12,#14..#31:begin
    result:=result+'\u00'+HexDigits[TPasLLMUInt8(Character) shr 4]+HexDigits[TPasLLMUInt8(Character) and $f];
   end;
   else begin
    result:=result+Character;
   end;
  end;
 end;
 result:=result+'"';
end;

function TPasLLMSafeTensors.AddTensorEntry:TPasLLMSafeTensorsTensor;
begin
 if length(fTensors)<=fCount then begin
  SetLength(fTensors,(fCount*2)+16);
 end;
 result:=TPasLLMSafeTensorsTensor.Create(self);
 fTensors[fCount]:=result;
 inc(fCount);
end;

function TPasLLMSafeTensors.GetTensor(const aIndex:TPasLLMInt32):TPasLLMSafeTensorsTensor;
begin
 if (aIndex>=0) and (aIndex<fCount) then begin
  result:=fTensors[aIndex];
 end else begin
  result:=nil;
 end;
end;

procedure TPasLLMSafeTensors.ReadStreamData(const aPosition,aSize:TPasLLMInt64;const aDestination:Pointer);
var Remaining,ChunkSize:TPasLLMInt64;
    Destination:PPasLLMUInt8;
begin
 if not assigned(fStream) then begin
  raise EPasLLMSafeTensors.Create('No stream to read tensor data from');
 end;
 fStream.Seek(aPosition,soBeginning);
 Destination:=aDestination;
 Remaining:=aSize;
 while Remaining>0 do begin
  if Remaining>MaximumReadChunkSize then begin
   ChunkSize:=MaximumReadChunkSize;
  end else begin
   ChunkSize:=Remaining;
  end;
  fStream.ReadBuffer(Destination^,ChunkSize);
  inc(Destination,ChunkSize);
  dec(Remaining,ChunkSize);
 end;
end;

procedure TPasLLMSafeTensors.Clear;
var Index:TPasLLMInt32;
begin
 {$if defined(fpc) and defined(unix) and (sizeof(pointer)=8)}
 if assigned(fMappedFile) then begin
  fpmunmap(fMappedFile,fMappedSize);
  fMappedFile:=nil;
  fMappedSize:=0;
 end;
 {$ifend}

 for Index:=0 to fCount-1 do begin
  FreeAndNil(fTensors[Index]);
 end;
 fTensors:=nil;
 fCount:=0;
 fMetaData.Clear;
 if fOwnsStream then begin
  FreeAndNil(fStream);
 end else begin
  fStream:=nil;
 end;
 fOwnsStream:=false;
 fDataStart:=0;
 fFileName:='';
end;

procedure TPasLLMSafeTensors.LoadFromStream(const aStream:TStream;const aOwnsStream:Boolean);
var HeaderSize,BeginOffset,EndOffset:TPasLLMUInt64;
    HeaderString:TPasLLMRawByteString;
    RootItem,Item,ShapeItem,OffsetsItem:TPasJSONItem;
    RootObject,TensorObject,MetaDataObject:TPasJSONItemObject;
    PropertyIndex,FieldIndex,DimensionIndex:TPasLLMSizeInt;
    Tensor:TPasLLMSafeTensorsTensor;
    Key:TPasLLMUTF8String;
begin

 Clear;

 fStream:=aStream;
 fOwnsStream:=aOwnsStream;

 // Header: little endian 64-bit length, followed by the JSON text
 HeaderSize:=0;
 fStream.Seek(0,soBeginning);
 fStream.ReadBuffer(HeaderSize,SizeOf(TPasLLMUInt64));
 if (HeaderSize=0) or (HeaderSize>TPasLLMUInt64(fStream.Size-8)) then begin
  raise EPasLLMSafeTensors.Create('Invalid safetensors header size');
 end;

 // Read the JSON header before resolving tensor data offsets.
 HeaderString:='';
 SetLength(HeaderString,HeaderSize);
 fStream.ReadBuffer(HeaderString[1],HeaderSize);
 fDataStart:=8+HeaderSize;

 RootItem:=TPasJSON.Parse(HeaderString,[],TPasJSONEncoding.UTF8);
 try

  if not (assigned(RootItem) and (RootItem is TPasJSONItemObject)) then begin
   raise EPasLLMSafeTensors.Create('Invalid safetensors header');
  end;
  RootObject:=TPasJSONItemObject(RootItem);

  for PropertyIndex:=0 to RootObject.Count-1 do begin

   Key:=RootObject.Keys[PropertyIndex];
   Item:=RootObject.Values[PropertyIndex];

   // Metadata, a flat map of strings
   if Key='__metadata__' then begin
    if assigned(Item) and (Item is TPasJSONItemObject) then begin
     MetaDataObject:=TPasJSONItemObject(Item);
     for FieldIndex:=0 to MetaDataObject.Count-1 do begin
      fMetaData.Add(MetaDataObject.Keys[FieldIndex],MetaDataObject.Values[FieldIndex].Clone);
     end;
    end;
    continue;
   end;

   if not (assigned(Item) and (Item is TPasJSONItemObject)) then begin
    raise EPasLLMSafeTensors.Create('Invalid entry "'+Key+'" in safetensors header');
   end;
   TensorObject:=TPasJSONItemObject(Item);

   // The standard fields of a tensor entry
   Tensor:=AddTensorEntry;
   Tensor.fName:=Key;
   Tensor.fDataTypeName:=TPasJSON.GetString(TensorObject.Properties['dtype'],'');
   Tensor.fDataType:=DataTypeFromString(Tensor.fDataTypeName);
   ShapeItem:=TensorObject.Properties['shape'];
   if assigned(ShapeItem) and (ShapeItem is TPasJSONItemArray) then begin
    SetLength(Tensor.fShape,TPasJSONItemArray(ShapeItem).Count);
    for DimensionIndex:=0 to TPasJSONItemArray(ShapeItem).Count-1 do begin
     Tensor.fShape[DimensionIndex]:=TPasJSON.GetInt64(TPasJSONItemArray(ShapeItem).Items[DimensionIndex],0);
    end;
   end;
   OffsetsItem:=TensorObject.Properties['data_offsets'];
   if not (assigned(OffsetsItem) and (OffsetsItem is TPasJSONItemArray) and (TPasJSONItemArray(OffsetsItem).Count=2)) then begin
    raise EPasLLMSafeTensors.Create('Tensor "'+Key+'" has no valid data offsets');
   end;
   BeginOffset:=TPasJSON.GetInt64(TPasJSONItemArray(OffsetsItem).Items[0],0);
   EndOffset:=TPasJSON.GetInt64(TPasJSONItemArray(OffsetsItem).Items[1],0);
   if (EndOffset<BeginOffset) or ((TPasLLMUInt64(fDataStart)+EndOffset)>TPasLLMUInt64(fStream.Size)) then begin
    raise EPasLLMSafeTensors.Create('Tensor "'+Key+'" has data offsets outside of the file');
   end;
   Tensor.fDataOffset:=BeginOffset;
   Tensor.fDataSize:=EndOffset-BeginOffset;

   // Everything else is kept as is, such as the qtype field of the native model format
   for FieldIndex:=0 to TensorObject.Count-1 do begin
    if (TensorObject.Keys[FieldIndex]<>'dtype') and
       (TensorObject.Keys[FieldIndex]<>'shape') and
       (TensorObject.Keys[FieldIndex]<>'data_offsets') then begin
     Tensor.fExtraFields.Add(TensorObject.Keys[FieldIndex],TensorObject.Values[FieldIndex].Clone);
    end;
   end;

  end;

 finally
  FreeAndNil(RootItem);
 end;

end;

procedure TPasLLMSafeTensors.LoadFromFile(const aFileName:TPasLLMUTF8String);
begin
 LoadFromStream(TFileStream.Create(String(aFileName),fmOpenRead or fmShareDenyWrite),true);
 fFileName:=aFileName;
end;

procedure TPasLLMSafeTensors.SaveToStream(const aStream:TStream);
var Header,Entry:TPasLLMUTF8String;
    Index,FieldIndex,DimensionIndex:TPasLLMSizeInt;
    Offset,HeaderSize:TPasLLMUInt64;
    Tensor:TPasLLMSafeTensorsTensor;
    Buffer:TPasLLMUInt8DynamicArray;
begin

 // Build the header with contiguous data offsets in tensor order
 Header:='{';
 if fMetaData.Count>0 then begin
  Header:=Header+'"__metadata__":{';
  for FieldIndex:=0 to fMetaData.Count-1 do begin
   if FieldIndex>0 then begin
    Header:=Header+',';
   end;
   Header:=Header+QuoteJSONString(fMetaData.Keys[FieldIndex])+':'+QuoteJSONString(TPasJSON.GetString(fMetaData.Values[FieldIndex],''));
  end;
  Header:=Header+'}';
  if fCount>0 then begin
   Header:=Header+',';
  end;
 end;

 // Lay out the tensor payloads in header order.
 Offset:=0;
 for Index:=0 to fCount-1 do begin
  Tensor:=fTensors[Index];
  Entry:=QuoteJSONString(Tensor.fName)+':{"dtype":'+QuoteJSONString(Tensor.fDataTypeName)+',"shape":[';
  for DimensionIndex:=0 to length(Tensor.fShape)-1 do begin
   if DimensionIndex>0 then begin
    Entry:=Entry+',';
   end;
   Entry:=Entry+IntToStr(Tensor.fShape[DimensionIndex]);
  end;
  Entry:=Entry+'],"data_offsets":['+IntToStr(Offset)+','+IntToStr(Offset+TPasLLMUInt64(Tensor.fDataSize))+']';
  for FieldIndex:=0 to Tensor.fExtraFields.Count-1 do begin
   Entry:=Entry+','+QuoteJSONString(Tensor.fExtraFields.Keys[FieldIndex])+':'+TPasJSON.Stringify(Tensor.fExtraFields.Values[FieldIndex]);
  end;
  Entry:=Entry+'}';
  if Index>0 then begin
   Header:=Header+',';
  end;
  Header:=Header+Entry;
  inc(Offset,Tensor.fDataSize);
 end;
 Header:=Header+'}';

 // The header length is padded with spaces to a multiple of eight
 while (length(Header) and 7)<>0 do begin
  Header:=Header+' ';
 end;

 // Write the padded JSON header and its length prefix.
 HeaderSize:=length(Header);
 aStream.WriteBuffer(HeaderSize,SizeOf(TPasLLMUInt64));
 aStream.WriteBuffer(Header[1],HeaderSize);

 // Tensor data, read back from the source stream where it is not held in memory
 Buffer:=nil;
 try
  for Index:=0 to fCount-1 do begin
   Tensor:=fTensors[Index];
   if Tensor.fDataSize>0 then begin
    if length(Tensor.fOwnedData)>0 then begin
     aStream.WriteBuffer(Tensor.fOwnedData[0],Tensor.fDataSize);
    end else begin
     SetLength(Buffer,Tensor.fDataSize);
     Tensor.ReadData(@Buffer[0]);
     aStream.WriteBuffer(Buffer[0],Tensor.fDataSize);
    end;
   end;
  end;
 finally
  Buffer:=nil;
 end;

end;

procedure TPasLLMSafeTensors.SaveToFile(const aFileName:TPasLLMUTF8String);
var Stream:TFileStream;
begin
 Stream:=TFileStream.Create(String(aFileName),fmCreate);
 try
  SaveToStream(Stream);
 finally
  FreeAndNil(Stream);
 end;
end;

function TPasLLMSafeTensors.IndexOf(const aName:TPasLLMUTF8String):TPasLLMInt32;
var Index:TPasLLMInt32;
begin
 result:=-1;
 for Index:=0 to fCount-1 do begin
  if fTensors[Index].fName=aName then begin
   result:=Index;
   break;
  end;
 end;
end;

function TPasLLMSafeTensors.Find(const aName:TPasLLMUTF8String):TPasLLMSafeTensorsTensor;
var Index:TPasLLMInt32;
begin
 Index:=IndexOf(aName);
 if Index>=0 then begin
  result:=fTensors[Index];
 end else begin
  result:=nil;
 end;
end;

function TPasLLMSafeTensors.AddTensor(const aName:TPasLLMUTF8String;const aDataType:TPasLLMSafeTensorsDataType;const aShape:array of TPasLLMInt64;const aData:Pointer;const aDataSize:TPasLLMInt64):TPasLLMSafeTensorsTensor;
var Index:TPasLLMSizeInt;
begin
 if IndexOf(aName)>=0 then begin
  raise EPasLLMSafeTensors.Create('Tensor "'+aName+'" already exists');
 end;
 result:=AddTensorEntry;
 result.fName:=aName;
 result.fDataType:=aDataType;
 result.fDataTypeName:=DataTypeNames[aDataType];
 SetLength(result.fShape,length(aShape));
 for Index:=0 to length(aShape)-1 do begin
  result.fShape[Index]:=aShape[Index];
 end;
 result.fDataOffset:=0;
 result.fDataSize:=aDataSize;
 SetLength(result.fOwnedData,aDataSize);
 if (aDataSize>0) and assigned(aData) then begin
  Move(aData^,result.fOwnedData[0],aDataSize);
 end;
end;

function TPasLLMSafeTensors.GetMetaData(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMUTF8String):TPasLLMUTF8String;
begin
 result:=TPasJSON.GetString(fMetaData.Properties[aKey],aDefault);
end;

// An existing string entry is updated in place, since TPasJSONItemObject.Delete moves too many entries
procedure TPasLLMSafeTensors.SetMetaData(const aKey,aValue:TPasLLMUTF8String);
var Item:TPasJSONItem;
begin
 Item:=fMetaData.Properties[aKey];
 if assigned(Item) and (Item is TPasJSONItemString) then begin
  TPasJSONItemString(Item).Value:=aValue;
 end else begin
  fMetaData.Add(aKey,TPasJSONItemString.Create(aValue));
 end;
end;

end.
