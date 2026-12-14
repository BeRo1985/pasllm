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
unit PasLLM.Loader.GGUF;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     PasLLM.Types;

type EPasLLMGGUF=class(Exception);

     // Value types of GGUF metadata, the ordinal values are the type codes stored in the file
     TPasLLMGGUFValueType=
      (
       U8,
       I8,
       U16,
       I16,
       U32,
       I32,
       F32,
       Bool,
       Str,
       Arr,
       U64,
       I64,
       F64
      );

     // Tensor types of GGUF (ggml types), the ordinal values are the type codes stored in the file. Q4_2, Q4_3,
     // Q4_0_4_4, Q4_0_4_8, Q4_0_8_8 and the IQ4_NL_x_y entries are retired type codes that only keep the numbering;
     // Unknown stands for any type code beyond the known ones
     TPasLLMGGMLType=
      (
       F32,
       F16,
       Q4_0,
       Q4_1,
       Q4_2,
       Q4_3,
       Q5_0,
       Q5_1,
       Q8_0,
       Q8_1,
       Q2_K,
       Q3_K,
       Q4_K,
       Q5_K,
       Q6_K,
       Q8_K,
       IQ2_XXS,
       IQ2_XS,
       IQ3_XXS,
       IQ1_S,
       IQ4_NL,
       IQ3_S,
       IQ2_S,
       IQ4_XS,
       I8,
       I16,
       I32,
       I64,
       F64,
       IQ1_M,
       BF16,
       Q4_0_4_4,
       Q4_0_4_8,
       Q4_0_8_8,
       TQ1_0,
       TQ2_0,
       IQ4_NL_4_4,
       IQ4_NL_4_8,
       IQ4_NL_8_8,
       MXFP4,
       NVFP4,
       Q1_0,
       Q2_0,
       Unknown
      );

     { TPasLLMGGMLTypeTraits }
     TPasLLMGGMLTypeTraits=record
      Name:TPasLLMUTF8String; // Name of the type in GGUF
      BlockSize:TPasLLMInt32; // Number of values per block, 0 for types without a known layout
      TypeSize:TPasLLMInt32; // Number of bytes per block
     end;
     PPasLLMGGMLTypeTraits=^TPasLLMGGMLTypeTraits;

     TPasLLMGGUFInt64DynamicArray=array of TPasLLMInt64;

     TPasLLMGGUFDoubleDynamicArray=array of TPasLLMDouble;

     TPasLLMGGUFDimensions=array of TPasLLMInt64;

     TPasLLMGGUFValue=class;

     TPasLLMGGUFValues=array of TPasLLMGGUFValue;

     { TPasLLMGGUFValue }
     TPasLLMGGUFValue=class
      private
       fName:TPasLLMUTF8String; // Metadata key, with the element indices appended for elements of nested arrays
       fValueType:TPasLLMGGUFValueType; // Type of the value
       fItemType:TPasLLMGGUFValueType; // Type of the elements, for arrays only
       fCount:TPasLLMInt64; // Number of elements, for arrays only
       fIntegerValue:TPasLLMInt64; // Integer and boolean scalars, unsigned 64-bit values keep their bit pattern
       fFloatValue:TPasLLMDouble; // Floating point scalars
       fStringValue:TPasLLMUTF8String; // String scalars
       fIntegerValues:TPasLLMGGUFInt64DynamicArray; // Elements of integer and boolean arrays
       fFloatValues:TPasLLMGGUFDoubleDynamicArray; // Elements of floating point arrays
       fStringValues:TPasLLMUTF8StringDynamicArray; // Elements of string arrays
       fItems:TPasLLMGGUFValues; // Elements of nested arrays, owned
       function GetTypeDescription:TPasLLMUTF8String;
       procedure RaiseTypeMismatch(const aExpected:TPasLLMUTF8String);
       function GetIntegerItem(const aIndex:TPasLLMInt64):TPasLLMInt64;
       function GetFloatItem(const aIndex:TPasLLMInt64):TPasLLMDouble;
       function GetStringItem(const aIndex:TPasLLMInt64):TPasLLMUTF8String;
       function GetItem(const aIndex:TPasLLMInt64):TPasLLMGGUFValue;
      public
       constructor Create;
       destructor Destroy; override;
       class function IsIntegerType(const aValueType:TPasLLMGGUFValueType):Boolean; static;
       class function IsFloatType(const aValueType:TPasLLMGGUFValueType):Boolean; static;
       function AsInteger:TPasLLMInt64;
       function AsFloat:TPasLLMDouble;
       function AsBoolean:Boolean;
       function AsString:TPasLLMUTF8String;
       function AsIntegerArray:TPasLLMGGUFInt64DynamicArray;
       function AsFloatArray:TPasLLMGGUFDoubleDynamicArray;
       function AsStringArray:TPasLLMUTF8StringDynamicArray;
       function GetDescription(const aMaximumItems:TPasLLMInt32):TPasLLMUTF8String;
      public
       property Name:TPasLLMUTF8String read fName;
       property ValueType:TPasLLMGGUFValueType read fValueType;
       property ItemType:TPasLLMGGUFValueType read fItemType;
       property Count:TPasLLMInt64 read fCount;
       property TypeDescription:TPasLLMUTF8String read GetTypeDescription;
       property IntegerItems[const aIndex:TPasLLMInt64]:TPasLLMInt64 read GetIntegerItem;
       property FloatItems[const aIndex:TPasLLMInt64]:TPasLLMDouble read GetFloatItem;
       property StringItems[const aIndex:TPasLLMInt64]:TPasLLMUTF8String read GetStringItem;
       property Items[const aIndex:TPasLLMInt64]:TPasLLMGGUFValue read GetItem;
     end;

     { TPasLLMGGUFNameIndex }
     TPasLLMGGUFNameIndex=class
      private
       fNames:TPasLLMUTF8StringDynamicArray; // Names in insertion order
       fCount:TPasLLMInt32; // Number of names
       fSlots:TPasLLMInt32DynamicArray; // Open addressing hash table of name indices, -1 for free slots
       fMask:TPasLLMInt32; // Size of the hash table minus one
       class function HashName(const aName:TPasLLMUTF8String):TPasLLMUInt32; static;
       function FindSlot(const aName:TPasLLMUTF8String):TPasLLMInt32;
       procedure Grow;
      public
       constructor Create;
       destructor Destroy; override;
       procedure Clear;
       function Add(const aName:TPasLLMUTF8String):TPasLLMInt32;
       function IndexOf(const aName:TPasLLMUTF8String):TPasLLMInt32;
      public
       property Count:TPasLLMInt32 read fCount;
     end;

     TPasLLMGGUF=class;

     { TPasLLMGGUFTensor }
     TPasLLMGGUFTensor=class
      private
       fGGUF:TPasLLMGGUF; // Container this tensor belongs to
       fName:TPasLLMUTF8String; // Name of the tensor
       fDimensions:TPasLLMGGUFDimensions; // Dimensions in GGUF order, innermost (contiguous) dimension first
       fTypeID:TPasLLMUInt32; // Type code as stored in the file
       fGGMLType:TPasLLMGGMLType; // Type, Unknown for type codes beyond the known ones
       fDataOffset:TPasLLMInt64; // Offset of the data relative to the start of the data section
       fDataSize:TPasLLMInt64; // Size of the data in bytes, -1 for types without a known layout
       fCountElements:TPasLLMInt64; // Number of values
       function GetCountDimensions:TPasLLMInt32;
       function GetDataPosition:TPasLLMInt64;
       function GetTypeName:TPasLLMUTF8String;
      public
       constructor Create(const aGGUF:TPasLLMGGUF); reintroduce;
       destructor Destroy; override;
       function GetDataPointer:Pointer;
       procedure ReadDataRange(const aOffset,aSize:TPasLLMInt64;const aDestination:Pointer);
       procedure ReadData(const aDestination:Pointer);
       function ReadAsFloats:TPasLLMFloatDynamicArray; overload;
       function ReadAsFloats(const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray; overload;
      public
       property GGUF:TPasLLMGGUF read fGGUF;
       property Name:TPasLLMUTF8String read fName;
       property Dimensions:TPasLLMGGUFDimensions read fDimensions;
       property CountDimensions:TPasLLMInt32 read GetCountDimensions;
       property TypeID:TPasLLMUInt32 read fTypeID;
       property GGMLType:TPasLLMGGMLType read fGGMLType;
       property TypeName:TPasLLMUTF8String read GetTypeName;
       property DataOffset:TPasLLMInt64 read fDataOffset;
       property DataPosition:TPasLLMInt64 read GetDataPosition;
       property DataSize:TPasLLMInt64 read fDataSize;
       property CountElements:TPasLLMInt64 read fCountElements;
     end;

     TPasLLMGGUFTensors=array of TPasLLMGGUFTensor;

     { TPasLLMGGUF }
     TPasLLMGGUF=class
      private
       fFileName:TPasLLMUTF8String; // File name, if loaded from a file
       fStream:TStream; // Stream the header and the tensor data are read from
       fOwnsStream:Boolean; // True if the stream is freed together with the container
       fStreamSize:TPasLLMInt64; // Size of the stream at load time
       fMappedFile:pointer;
       fVersion:TPasLLMUInt32; // GGUF version, 2 or 3
       fAlignment:TPasLLMInt64; // Alignment of the data section and of every tensor in it
       fDataStart:TPasLLMInt64; // Position of the data section in the stream
       fKeys:TPasLLMGGUFNameIndex; // Metadata keys in file order
       fValues:TPasLLMGGUFValues; // Metadata values in file order
       fTensorNames:TPasLLMGGUFNameIndex; // Tensor names in file order
       fTensors:TPasLLMGGUFTensors; // Tensors in file order
       fCount:TPasLLMInt32; // Number of tensors
       fHeaderBuffer:TPasLLMUInt8DynamicArray; // Read buffer for the header, only used while loading
       fHeaderBufferStart:TPasLLMInt64; // Stream position of the first byte in the header buffer
       fHeaderBufferFill:TPasLLMInt64; // Number of valid bytes in the header buffer
       fHeaderBufferPosition:TPasLLMInt64; // Read position inside the header buffer
       function GetKeyCount:TPasLLMInt32;
       function GetKey(const aIndex:TPasLLMInt32):TPasLLMUTF8String;
       function GetValue(const aIndex:TPasLLMInt32):TPasLLMGGUFValue;
       function GetTensor(const aIndex:TPasLLMInt32):TPasLLMGGUFTensor;
       function GetCheckedTensor(const aIndex:TPasLLMInt32):TPasLLMGGUFTensor;
       function GetHeaderPosition:TPasLLMInt64;
       function GetHeaderRemaining:TPasLLMInt64;
       procedure FillHeaderBuffer;
       procedure ReadHeader(const aDestination:Pointer;const aSize:TPasLLMInt64);
       function ReadHeaderUInt32:TPasLLMUInt32;
       function ReadHeaderUInt64:TPasLLMUInt64;
       function ReadHeaderCount(const aMinimumItemSize:TPasLLMInt64;const aWhat:TPasLLMUTF8String):TPasLLMInt64;
       function ReadHeaderString:TPasLLMUTF8String;
       function ReadHeaderValueType:TPasLLMGGUFValueType;
       function ReadHeaderInteger(const aValueType:TPasLLMGGUFValueType):TPasLLMInt64;
       function ReadHeaderFloat(const aValueType:TPasLLMGGUFValueType):TPasLLMDouble;
       procedure ReadHeaderValue(const aValue:TPasLLMGGUFValue;const aValueType:TPasLLMGGUFValueType;const aDepth:TPasLLMInt32);
       procedure ReadHeaderTensorInfo(const aTensor:TPasLLMGGUFTensor);
       procedure ReadStreamData(const aPosition,aSize:TPasLLMInt64;const aDestination:Pointer);
      public
       constructor Create;
       destructor Destroy; override;
       class function GGMLTypeFromID(const aTypeID:TPasLLMUInt32):TPasLLMGGMLType; static;
       class function GGMLTypeName(const aGGMLType:TPasLLMGGMLType):TPasLLMUTF8String; static;
       class function GGMLTypeBlockSize(const aGGMLType:TPasLLMGGMLType):TPasLLMInt32; static;
       class function GGMLTypeSize(const aGGMLType:TPasLLMGGMLType):TPasLLMInt32; static;
       class function CanDequantize(const aGGMLType:TPasLLMGGMLType):Boolean; static;
       class procedure Dequantize(const aGGMLType:TPasLLMGGMLType;const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCount:TPasLLMSizeInt); static;
       class function ValueTypeName(const aValueType:TPasLLMGGUFValueType):TPasLLMUTF8String; static;
       procedure Clear;
       procedure LoadFromStream(const aStream:TStream;const aOwnsStream:Boolean);
       procedure LoadFromFile(const aFileName:TPasLLMUTF8String);
       function IndexOfKey(const aKey:TPasLLMUTF8String):TPasLLMInt32;
       function HasKey(const aKey:TPasLLMUTF8String):Boolean;
       function FindValue(const aKey:TPasLLMUTF8String):TPasLLMGGUFValue;
       function GetString(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMUTF8String=''):TPasLLMUTF8String;
       function GetInteger(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMInt64=0):TPasLLMInt64;
       function GetFloat(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMDouble=0.0):TPasLLMDouble;
       function GetBoolean(const aKey:TPasLLMUTF8String;const aDefault:Boolean=false):Boolean;
       function GetStringArray(const aKey:TPasLLMUTF8String):TPasLLMUTF8StringDynamicArray;
       function GetIntegerArray(const aKey:TPasLLMUTF8String):TPasLLMGGUFInt64DynamicArray;
       function GetFloatArray(const aKey:TPasLLMUTF8String):TPasLLMGGUFDoubleDynamicArray;
       function IndexOf(const aName:TPasLLMUTF8String):TPasLLMInt32;
       function Find(const aName:TPasLLMUTF8String):TPasLLMGGUFTensor;
       procedure ReadTensorData(const aIndex:TPasLLMInt32;const aDestination:Pointer);
       function ReadTensorAsFloats(const aIndex:TPasLLMInt32):TPasLLMFloatDynamicArray;
      public
       property FileName:TPasLLMUTF8String read fFileName;
       property Version:TPasLLMUInt32 read fVersion;
       property Alignment:TPasLLMInt64 read fAlignment;
       property DataStart:TPasLLMInt64 read fDataStart;
       property KeyCount:TPasLLMInt32 read GetKeyCount;
       property Keys[const aIndex:TPasLLMInt32]:TPasLLMUTF8String read GetKey;
       property Values[const aIndex:TPasLLMInt32]:TPasLLMGGUFValue read GetValue;
       property Count:TPasLLMInt32 read fCount;
       property Tensors[const aIndex:TPasLLMInt32]:TPasLLMGGUFTensor read GetTensor; default;
     end;

// Scales indexed by the complete byte stored in each FP4 group.
function PasLLMScaleE4M3(const aCode:TPasLLMUInt8):TPasLLMFloat; {$ifdef fpc}inline;{$endif}
function PasLLMScaleE8M0(const aCode:TPasLLMUInt8):TPasLLMFloat; {$ifdef fpc}inline;{$endif}

implementation

uses {$if defined(fpc) and defined(unix)}BaseUnix,{$ifend}
     {$ifdef Windows}Windows,{$endif}
     {$ifdef cpuamd64}PasLLM.Tensor,{$endif}Math,PasLLM.Loader.GGUF.IQ;

type TPasLLMGGUFSubBlockScales=array[0..15] of TPasLLMFloat;

const GGUFMagic=TPasLLMUInt32($46554747);

      DefaultAlignment=32;

      // GGUF stores at most four dimensions per tensor
      MaximumDimensions=4;

      // Limit for the nesting of metadata arrays, against stack exhaustion on damaged files
      MaximumNestingDepth=16;

      // Limit for a single metadata string or tensor name
      MaximumStringLength=TPasLLMInt64(1) shl 30;

      HeaderBufferSize=65536;

      // Upper bound for a single stream read, since TStream.ReadBuffer takes a 32-bit count
      MaximumReadChunkSize=TPasLLMInt64(1) shl 30;

      // Amount of quantized data read and dequantized in one step
      DequantizationChunkSize=TPasLLMInt64(1) shl 24;

      // Size of a metadata key with an empty name and its type code, the smallest possible key-value pair minus the value
      MinimumKeyValueSize=12;

      // Size of a tensor info with an empty name and no dimensions
      MinimumTensorInfoSize=24;

      ValueTypeNames:array[TPasLLMGGUFValueType] of TPasLLMUTF8String=
       (
        'UINT8',
        'INT8',
        'UINT16',
        'INT16',
        'UINT32',
        'INT32',
        'FLOAT32',
        'BOOL',
        'STRING',
        'ARRAY',
        'UINT64',
        'INT64',
        'FLOAT64'
       );

      // Smallest encoded size of a value of each type, a string or an array without content
      ValueTypeMinimumSizes:array[TPasLLMGGUFValueType] of TPasLLMInt32=
       (
        1,
        1,
        2,
        2,
        4,
        4,
        4,
        1,
        8,
        12,
        8,
        8,
        8
       );

      GGMLTypeTraits:array[TPasLLMGGMLType] of TPasLLMGGMLTypeTraits=
       (
        (Name:'F32';BlockSize:1;TypeSize:4),
        (Name:'F16';BlockSize:1;TypeSize:2),
        (Name:'Q4_0';BlockSize:32;TypeSize:18),
        (Name:'Q4_1';BlockSize:32;TypeSize:20),
        (Name:'Q4_2';BlockSize:0;TypeSize:0),
        (Name:'Q4_3';BlockSize:0;TypeSize:0),
        (Name:'Q5_0';BlockSize:32;TypeSize:22),
        (Name:'Q5_1';BlockSize:32;TypeSize:24),
        (Name:'Q8_0';BlockSize:32;TypeSize:34),
        (Name:'Q8_1';BlockSize:32;TypeSize:36),
        (Name:'Q2_K';BlockSize:256;TypeSize:84),
        (Name:'Q3_K';BlockSize:256;TypeSize:110),
        (Name:'Q4_K';BlockSize:256;TypeSize:144),
        (Name:'Q5_K';BlockSize:256;TypeSize:176),
        (Name:'Q6_K';BlockSize:256;TypeSize:210),
        (Name:'Q8_K';BlockSize:256;TypeSize:292),
        (Name:'IQ2_XXS';BlockSize:256;TypeSize:66),
        (Name:'IQ2_XS';BlockSize:256;TypeSize:74),
        (Name:'IQ3_XXS';BlockSize:256;TypeSize:98),
        (Name:'IQ1_S';BlockSize:256;TypeSize:50),
        (Name:'IQ4_NL';BlockSize:32;TypeSize:18),
        (Name:'IQ3_S';BlockSize:256;TypeSize:110),
        (Name:'IQ2_S';BlockSize:256;TypeSize:82),
        (Name:'IQ4_XS';BlockSize:256;TypeSize:136),
        (Name:'I8';BlockSize:1;TypeSize:1),
        (Name:'I16';BlockSize:1;TypeSize:2),
        (Name:'I32';BlockSize:1;TypeSize:4),
        (Name:'I64';BlockSize:1;TypeSize:8),
        (Name:'F64';BlockSize:1;TypeSize:8),
        (Name:'IQ1_M';BlockSize:256;TypeSize:56),
        (Name:'BF16';BlockSize:1;TypeSize:2),
        (Name:'Q4_0_4_4';BlockSize:0;TypeSize:0),
        (Name:'Q4_0_4_8';BlockSize:0;TypeSize:0),
        (Name:'Q4_0_8_8';BlockSize:0;TypeSize:0),
        (Name:'TQ1_0';BlockSize:256;TypeSize:54),
        (Name:'TQ2_0';BlockSize:256;TypeSize:66),
        (Name:'IQ4_NL_4_4';BlockSize:0;TypeSize:0),
        (Name:'IQ4_NL_4_8';BlockSize:0;TypeSize:0),
        (Name:'IQ4_NL_8_8';BlockSize:0;TypeSize:0),
        (Name:'MXFP4';BlockSize:32;TypeSize:17),
        (Name:'NVFP4';BlockSize:64;TypeSize:36),
        (Name:'Q1_0';BlockSize:128;TypeSize:18),
        (Name:'Q2_0';BlockSize:64;TypeSize:18),
        (Name:'Unknown';BlockSize:0;TypeSize:0)
       );

// Quotes a string for display, with control characters escaped and the length limited
function QuoteText(const aText:TPasLLMUTF8String;const aMaximumLength:TPasLLMSizeInt):TPasLLMUTF8String;
const HexDigits:array[0..15] of TPasLLMRawByteChar='0123456789abcdef';
var Index,Count:TPasLLMSizeInt;
    Character:TPasLLMRawByteChar;
begin
 Count:=length(aText);
 if Count>aMaximumLength then begin
  Count:=aMaximumLength;

  // Do not cut a UTF-8 sequence in the middle
  while (Count>0) and ((TPasLLMUInt8(aText[Count+1]) and $c0)=$80) do begin
   dec(Count);
  end;
 end;
 result:='"';
 for Index:=1 to Count do begin
  Character:=aText[Index];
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
    result:=result+'\x'+HexDigits[TPasLLMUInt8(Character) shr 4]+HexDigits[TPasLLMUInt8(Character) and $f];
   end;
   else begin
    result:=result+Character;
   end;
  end;
 end;
 result:=result+'"';
 if Count<length(aText) then begin
  result:=result+'...';
 end;
end;

// Converts an IEEE 754 half precision value into single precision, exact for all inputs: signed zeros, subnormals,
// infinities and NaN with its payload
function ConvertHalfToSingle(const aValue:TPasLLMUInt32):TPasLLMFloat;
var Sign,Exponent,Mantissa,Bits:TPasLLMUInt32;
begin
 Sign:=(aValue and $8000) shl 16;
 Exponent:=(aValue shr 10) and $1f;
 Mantissa:=aValue and $3ff;
 if (Exponent<>0) and (Exponent<>31) then begin
  Bits:=(Sign or ((Exponent+(127-15)) shl 23)) or (Mantissa shl 13);
 end else if Exponent=31 then begin
  Bits:=(Sign or TPasLLMUInt32($7f800000)) or (Mantissa shl 13);
 end else if Mantissa=0 then begin
  Bits:=Sign;
 end else begin
  // Subnormal: shift the mantissa up until the implicit bit appears
  Exponent:=(127-15)+1;
  while (Mantissa and $400)=0 do begin
   Mantissa:=Mantissa shl 1;
   dec(Exponent);
  end;
  Bits:=(Sign or (Exponent shl 23)) or ((Mantissa and $3ff) shl 13);
 end;
 result:=PPasLLMFloat(Pointer(@Bits))^;
end;

// Converts a bfloat16 value, the upper half of a single precision value
function ConvertBFloat16ToSingle(const aValue:TPasLLMUInt32):TPasLLMFloat; inline;
var Bits:TPasLLMUInt32;
begin
 Bits:=aValue shl 16;
 result:=PPasLLMFloat(Pointer(@Bits))^;
end;

// Reads a little endian IEEE 754 half precision value at a byte offset of a block
function ReadHalf(const aBlock:PPasLLMUInt8Array;const aOffset:TPasLLMSizeInt):TPasLLMFloat; inline;
begin
 result:=ConvertHalfToSingle(TPasLLMUInt32(aBlock^[aOffset]) or (TPasLLMUInt32(aBlock^[aOffset+1]) shl 8));
end;

// Reads a little endian 32-bit value at a byte offset of a block, without any alignment requirement
function ReadUInt32(const aBlock:PPasLLMUInt8Array;const aOffset:TPasLLMSizeInt):TPasLLMUInt32; inline;
begin
 result:=((TPasLLMUInt32(aBlock^[aOffset]) or
           (TPasLLMUInt32(aBlock^[aOffset+1]) shl 8)) or
          (TPasLLMUInt32(aBlock^[aOffset+2]) shl 16)) or
         (TPasLLMUInt32(aBlock^[aOffset+3]) shl 24);
end;

// Unpacks the 6-bit scale and minimum of sub-block aIndex from the 12 packed bytes of Q4_K and Q5_K: sub-blocks 0..3
// keep both in the low six bits of bytes 0..3 and 4..7, sub-blocks 4..7 keep their low four bits in the nibbles of
// bytes 8..11 and their high two bits in the top bits of bytes 0..7
procedure GetScaleMinimumK4(const aScales:PPasLLMUInt8Array;const aIndex:TPasLLMSizeInt;out aScale,aMinimum:TPasLLMUInt32);
begin
 if aIndex<4 then begin
  aScale:=aScales^[aIndex] and 63;
  aMinimum:=aScales^[aIndex+4] and 63;
 end else begin
  aScale:=(aScales^[aIndex+4] and $f) or ((aScales^[aIndex-4] shr 6) shl 4);
  aMinimum:=(aScales^[aIndex+4] shr 4) or ((aScales^[aIndex] shr 6) shl 4);
 end;
end;

// F16: IEEE 754 half precision values
procedure DequantizeF16(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  aDestination^[Index]:=ConvertHalfToSingle(PPasLLMUInt16Array(aSource)^[Index]);
 end;
end;

// BF16: the upper halves of IEEE 754 single precision values
procedure DequantizeBF16(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  aDestination^[Index]:=ConvertBFloat16ToSingle(PPasLLMUInt16Array(aSource)^[Index]);
 end;
end;

// Q4_0: blocks of 32 values in 18 bytes, an fp16 scale and 16 bytes of 4-bit values with an offset of 8; the low
// nibbles hold values 0..15, the high nibbles values 16..31
procedure DequantizeQ4_0(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,Index:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    Scale,LowValue,HighValue:TPasLLMFloat;
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*18];
  Destination:=@aDestination^[BlockIndex*32];
  Scale:=ReadHalf(Block,0);
  for Index:=0 to 15 do begin
   LowValue:=TPasLLMInt32(Block^[2+Index] and $f)-8;
   HighValue:=TPasLLMInt32(Block^[2+Index] shr 4)-8;
   Destination^[Index]:=LowValue*Scale;
   Destination^[Index+16]:=HighValue*Scale;
  end;
 end;
end;

// Q4_1: blocks of 32 values in 20 bytes, an fp16 scale, an fp16 minimum and 16 bytes of unsigned 4-bit values in the
// nibble order of Q4_0
procedure DequantizeQ4_1(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,Index:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    Scale,Minimum,LowValue,HighValue:TPasLLMFloat;
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*20];
  Destination:=@aDestination^[BlockIndex*32];
  Scale:=ReadHalf(Block,0);
  Minimum:=ReadHalf(Block,2);
  for Index:=0 to 15 do begin
   LowValue:=Block^[4+Index] and $f;
   HighValue:=Block^[4+Index] shr 4;
   Destination^[Index]:=(LowValue*Scale)+Minimum;
   Destination^[Index+16]:=(HighValue*Scale)+Minimum;
  end;
 end;
end;

// Q5_0: blocks of 32 values in 22 bytes, an fp16 scale, 32 fifth bits (bit i belongs to value i) and the low four bits
// in the nibble order of Q4_0, with an offset of 16
procedure DequantizeQ5_0(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,Index:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    HighBits:TPasLLMUInt32;
    Scale,LowValue,HighValue:TPasLLMFloat;
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*22];
  Destination:=@aDestination^[BlockIndex*32];
  Scale:=ReadHalf(Block,0);
  HighBits:=ReadUInt32(Block,2);
  for Index:=0 to 15 do begin
   LowValue:=TPasLLMInt32((Block^[6+Index] and $f) or (((HighBits shr Index) and 1) shl 4))-16;
   HighValue:=TPasLLMInt32((Block^[6+Index] shr 4) or (((HighBits shr (Index+16)) and 1) shl 4))-16;
   Destination^[Index]:=LowValue*Scale;
   Destination^[Index+16]:=HighValue*Scale;
  end;
 end;
end;

// Q5_1: blocks of 32 values in 24 bytes, an fp16 scale, an fp16 minimum, 32 fifth bits and the low four bits in the
// nibble order of Q4_0, unsigned
procedure DequantizeQ5_1(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,Index:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    HighBits:TPasLLMUInt32;
    Scale,Minimum,LowValue,HighValue:TPasLLMFloat;
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*24];
  Destination:=@aDestination^[BlockIndex*32];
  Scale:=ReadHalf(Block,0);
  Minimum:=ReadHalf(Block,2);
  HighBits:=ReadUInt32(Block,4);
  for Index:=0 to 15 do begin
   LowValue:=(Block^[8+Index] and $f) or (((HighBits shr Index) and 1) shl 4);
   HighValue:=(Block^[8+Index] shr 4) or (((HighBits shr (Index+16)) and 1) shl 4);
   Destination^[Index]:=(LowValue*Scale)+Minimum;
   Destination^[Index+16]:=(HighValue*Scale)+Minimum;
  end;
 end;
end;

// Q8_0: blocks of 32 values in 34 bytes, an fp16 scale and 32 signed bytes
procedure DequantizeQ8_0(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,Index:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    Scale,Value:TPasLLMFloat;
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*34];
  Destination:=@aDestination^[BlockIndex*32];
  Scale:=ReadHalf(Block,0);
  for Index:=0 to 31 do begin
   Value:=TPasLLMInt8(Block^[2+Index]);
   Destination^[Index]:=Value*Scale;
  end;
 end;
end;

// Q2_K: blocks of 256 values in 84 bytes: 16 bytes of 4-bit scales (low nibble) and minimums (high nibble) for the 16
// sub-blocks of 16 values, 64 bytes of 2-bit values, an fp16 super-block scale and an fp16 super-block minimum. Each
// half of 128 values uses 32 bytes, the bit pairs 0..3 of these bytes give four groups of 32 values, and each group is
// two sub-blocks: bytes 0..15 and bytes 16..31
procedure DequantizeQ2_K(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,HalfIndex,ShiftIndex,PartIndex,Index,ScaleIndex,OutputIndex,QuantOffset,Shift:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    ScaleByte:TPasLLMUInt32;
    Scale,Minimum,SubScale,SubMinimum,Factor,Value:TPasLLMFloat;
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*84];
  Destination:=@aDestination^[BlockIndex*256];
  Scale:=ReadHalf(Block,80);
  Minimum:=ReadHalf(Block,82);
  ScaleIndex:=0;
  OutputIndex:=0;
  for HalfIndex:=0 to 1 do begin
   QuantOffset:=16+(HalfIndex*32);
   for ShiftIndex:=0 to 3 do begin
    Shift:=ShiftIndex*2;
    for PartIndex:=0 to 1 do begin
     ScaleByte:=Block^[ScaleIndex];
     inc(ScaleIndex);
     Factor:=ScaleByte and $f;
     SubScale:=Scale*Factor;
     Factor:=ScaleByte shr 4;
     SubMinimum:=Minimum*Factor;
     for Index:=0 to 15 do begin
      Value:=(Block^[(QuantOffset+(PartIndex*16))+Index] shr Shift) and 3;
      Destination^[OutputIndex]:=(SubScale*Value)-SubMinimum;
      inc(OutputIndex);
     end;
    end;
   end;
  end;
 end;
end;

// Q3_K: blocks of 256 values in 110 bytes: 32 bytes of high bits, 64 bytes of low 2-bit values, 12 bytes of 16 packed
// signed 6-bit scales and an fp16 super-block scale. The low bits follow the layout of Q2_K; bit j of the high-bit
// byte i belongs to value i+(32*j) and, when clear, subtracts 4. Scale s keeps its low four bits in byte s (s<8) or in
// the high nibble of byte s-8 and its high two bits in bits 2*(s div 4) of byte 8+(s mod 4), with an offset of 32
procedure DequantizeQ3_K(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,HalfIndex,ShiftIndex,PartIndex,Index,ScaleIndex,OutputIndex,QuantOffset,ByteIndex,Shift:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    LowBits,HighBits,Mask:TPasLLMUInt32;
    QuantValue:TPasLLMInt32;
    Scale,SubScale,Factor,Value:TPasLLMFloat;
    SubScales:TPasLLMGGUFSubBlockScales;
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*110];
  Destination:=@aDestination^[BlockIndex*256];
  Scale:=ReadHalf(Block,108);

  // Unpack the 16 sub-block scales
  for ScaleIndex:=0 to 15 do begin
   if ScaleIndex<8 then begin
    LowBits:=Block^[96+ScaleIndex] and $f;
   end else begin
    LowBits:=Block^[88+ScaleIndex] shr 4;
   end;
   HighBits:=(Block^[104+(ScaleIndex and 3)] shr ((ScaleIndex shr 2)*2)) and 3;
   Factor:=TPasLLMInt32(LowBits or (HighBits shl 4))-32;
   SubScales[ScaleIndex]:=Scale*Factor;
  end;

  // Combine the low bits with the high-bit mask
  ScaleIndex:=0;
  OutputIndex:=0;
  Mask:=1;
  for HalfIndex:=0 to 1 do begin
   QuantOffset:=32+(HalfIndex*32);
   for ShiftIndex:=0 to 3 do begin
    Shift:=ShiftIndex*2;
    for PartIndex:=0 to 1 do begin
     SubScale:=SubScales[ScaleIndex];
     inc(ScaleIndex);
     for Index:=0 to 15 do begin
      ByteIndex:=(PartIndex*16)+Index;
      QuantValue:=TPasLLMInt32((Block^[QuantOffset+ByteIndex] shr Shift) and 3);
      if (Block^[ByteIndex] and Mask)=0 then begin
       dec(QuantValue,4);
      end;
      Value:=QuantValue;
      Destination^[OutputIndex]:=SubScale*Value;
      inc(OutputIndex);
     end;
    end;
    Mask:=Mask shl 1;
   end;
  end;

 end;
end;

{$ifdef cpuamd64}
// Expand both nibbles of a 64-weight group with their independent scales and minimums.
procedure ExpandQ4Group(const aCodes:pointer;const aOutput:PPasLLMFloatArray;const aFactors:PPasLLMFloatArray);
                        assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vbroadcastss ymm1,dword ptr [r8]
 vbroadcastss ymm2,dword ptr [r8+4]
 vbroadcastss ymm3,dword ptr [r8+8]
 vbroadcastss ymm4,dword ptr [r8+12]
 mov eax,4
@Group:
 vpmovzxbd ymm0,qword ptr [rcx]
 vpslld ymm5,ymm0,28
 vpsrld ymm5,ymm5,28
 vcvtdq2ps ymm5,ymm5
 vmulps ymm5,ymm5,ymm1
 vsubps ymm5,ymm5,ymm2
 vmovups [rdx],ymm5
 vpsrld ymm0,ymm0,4
 vcvtdq2ps ymm0,ymm0
 vmulps ymm0,ymm0,ymm3
 vsubps ymm0,ymm0,ymm4
 vmovups [rdx+128],ymm0
 add rcx,8
 add rdx,32
 dec eax
 jnz @Group
 vzeroupper
end;
{$endif}

// Q4_K: blocks of 256 values in 144 bytes: an fp16 super-block scale, an fp16 super-block minimum, 12 bytes of packed
// 6-bit scales and minimums for 8 sub-blocks of 32 values, and 128 bytes of 4-bit values; each group of 64 values uses
// 32 bytes, the low nibbles for the first sub-block and the high nibbles for the second
procedure DequantizeQ4_K(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,GroupIndex,Index,QuantOffset,OutputOffset:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    ScaleBits,MinimumBits:TPasLLMUInt32;
    Scale,Minimum,FirstScale,FirstMinimum,SecondScale,SecondMinimum,Factor,Value:TPasLLMFloat;
    {$ifdef cpuamd64}
    Factors:TPasLLMGGUFSubBlockScales;
    {$endif}
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*144];
  Destination:=@aDestination^[BlockIndex*256];
  Scale:=ReadHalf(Block,0);
  Minimum:=ReadHalf(Block,2);
  for GroupIndex:=0 to 3 do begin
   GetScaleMinimumK4(@Block^[4],GroupIndex*2,ScaleBits,MinimumBits);
   Factor:=ScaleBits;
   FirstScale:=Scale*Factor;
   Factor:=MinimumBits;
   FirstMinimum:=Minimum*Factor;
   GetScaleMinimumK4(@Block^[4],(GroupIndex*2)+1,ScaleBits,MinimumBits);
   Factor:=ScaleBits;
   SecondScale:=Scale*Factor;
   Factor:=MinimumBits;
   SecondMinimum:=Minimum*Factor;
   QuantOffset:=16+(GroupIndex*32);
   OutputOffset:=GroupIndex*64;
   {$ifdef cpuamd64}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    Factors[0]:=FirstScale;
    Factors[1]:=FirstMinimum;
    Factors[2]:=SecondScale;
    Factors[3]:=SecondMinimum;
    ExpandQ4Group(@Block^[QuantOffset],@Destination^[OutputOffset],@Factors[0]);
    continue;
   end;
   {$endif}
   for Index:=0 to 31 do begin
    Value:=Block^[QuantOffset+Index] and $f;
    Destination^[OutputOffset+Index]:=(FirstScale*Value)-FirstMinimum;
    Value:=Block^[QuantOffset+Index] shr 4;
    Destination^[(OutputOffset+32)+Index]:=(SecondScale*Value)-SecondMinimum;
   end;
  end;
 end;
end;

// Q5_K: blocks of 256 values in 176 bytes: the fields of Q4_K with 32 bytes of fifth bits between the scales and the
// low bits; bit 2*g of high-bit byte i belongs to value i of the first sub-block of group g, bit 2*g+1 to value i of
// the second
procedure DequantizeQ5_K(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,GroupIndex,Index,QuantOffset,OutputOffset:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    ScaleBits,MinimumBits,LowMask,HighMask:TPasLLMUInt32;
    QuantValue:TPasLLMInt32;
    Scale,Minimum,FirstScale,FirstMinimum,SecondScale,SecondMinimum,Factor,Value:TPasLLMFloat;
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*176];
  Destination:=@aDestination^[BlockIndex*256];
  Scale:=ReadHalf(Block,0);
  Minimum:=ReadHalf(Block,2);
  for GroupIndex:=0 to 3 do begin
   GetScaleMinimumK4(@Block^[4],GroupIndex*2,ScaleBits,MinimumBits);
   Factor:=ScaleBits;
   FirstScale:=Scale*Factor;
   Factor:=MinimumBits;
   FirstMinimum:=Minimum*Factor;
   GetScaleMinimumK4(@Block^[4],(GroupIndex*2)+1,ScaleBits,MinimumBits);
   Factor:=ScaleBits;
   SecondScale:=Scale*Factor;
   Factor:=MinimumBits;
   SecondMinimum:=Minimum*Factor;
   QuantOffset:=48+(GroupIndex*32);
   OutputOffset:=GroupIndex*64;
   LowMask:=TPasLLMUInt32(1) shl (GroupIndex*2);
   HighMask:=TPasLLMUInt32(2) shl (GroupIndex*2);
   for Index:=0 to 31 do begin
    QuantValue:=Block^[QuantOffset+Index] and $f;
    if (Block^[16+Index] and LowMask)<>0 then begin
     inc(QuantValue,16);
    end;
    Value:=QuantValue;
    Destination^[OutputOffset+Index]:=(FirstScale*Value)-FirstMinimum;
    QuantValue:=Block^[QuantOffset+Index] shr 4;
    if (Block^[16+Index] and HighMask)<>0 then begin
     inc(QuantValue,16);
    end;
    Value:=QuantValue;
    Destination^[(OutputOffset+32)+Index]:=(SecondScale*Value)-SecondMinimum;
   end;
  end;
 end;
end;

{$ifdef cpuamd64}
type TPasLLMQ6Group=record
      LowShift:TPasLLMUInt32;
      HighShift:TPasLLMUInt32;
      FirstScale:TPasLLMFloat;
      SecondScale:TPasLLMFloat;
     end;
     PPasLLMQ6Group=^TPasLLMQ6Group;

// Combine two bit planes into 32 signed weights and apply the scale of each 16-value group.
procedure ExpandQ6Group(const aLow,aHigh:pointer;const aOutput:PPasLLMFloatArray;const aGroup:PPasLLMQ6Group);
                        assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
 {$ifndef fpc}
 .noframe
 {$endif}
 vmovdqu ymm0,[rcx]
 vmovdqu ymm1,[rdx]
 vmovd xmm2,dword ptr [r9]
 vpsrlw ymm0,ymm0,xmm2
 mov eax,$0f0f0f0f
 vmovd xmm3,eax
 vpbroadcastd ymm3,xmm3
 vpand ymm0,ymm0,ymm3
 vmovd xmm2,dword ptr [r9+4]
 vpsrlw ymm1,ymm1,xmm2
 vpsllw ymm1,ymm1,4
 mov eax,$30303030
 vmovd xmm3,eax
 vpbroadcastd ymm3,xmm3
 vpand ymm1,ymm1,ymm3
 vpor ymm0,ymm0,ymm1
 mov eax,$20202020
 vmovd xmm3,eax
 vpbroadcastd ymm3,xmm3
 vpsubb ymm0,ymm0,ymm3

 vextracti128 xmm1,ymm0,1
 vbroadcastss ymm4,dword ptr [r9+8]
 vbroadcastss ymm5,dword ptr [r9+12]
 vpmovsxbd ymm2,xmm0
 vpsrldq xmm0,xmm0,8
 vpmovsxbd ymm0,xmm0
 vcvtdq2ps ymm2,ymm2
 vcvtdq2ps ymm0,ymm0
 vmulps ymm2,ymm2,ymm4
 vmulps ymm0,ymm0,ymm4
 vmovups [r8],ymm2
 vmovups [r8+32],ymm0
 vpmovsxbd ymm2,xmm1
 vpsrldq xmm1,xmm1,8
 vpmovsxbd ymm1,xmm1
 vcvtdq2ps ymm2,ymm2
 vcvtdq2ps ymm1,ymm1
 vmulps ymm2,ymm2,ymm5
 vmulps ymm1,ymm1,ymm5
 vmovups [r8+64],ymm2
 vmovups [r8+96],ymm1
 vzeroupper
end;
{$endif}

// Q6_K: blocks of 256 values in 210 bytes: 128 bytes of low 4-bit values, 64 bytes of high 2-bit values, 16 signed
// 8-bit scales for sub-blocks of 16 values and an fp16 super-block scale, with an offset of 32. Each half of 128
// values uses 64 low bytes and 32 high bytes: value i+(32*q) of the half takes the low nibble (q 0, 1) or high nibble
// (q 2, 3) of low byte i+(32*(q mod 2)) and bits 2*q of high byte i
procedure DequantizeQ6_K(const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCountBlocks:TPasLLMSizeInt);
var BlockIndex,HalfIndex,Index,ScaleIndex,LowOffset,HighOffset,ScaleOffset:TPasLLMSizeInt;
    Block:PPasLLMUInt8Array;
    Destination:PPasLLMFloatArray;
    HighByte:TPasLLMUInt32;
    Scale,Factor,Value:TPasLLMFloat;
    SubScales:TPasLLMGGUFSubBlockScales;
    {$ifdef cpuamd64}
    Group:TPasLLMQ6Group;
    Quarter:TPasLLMInt32;
    {$endif}
begin
 for BlockIndex:=0 to aCountBlocks-1 do begin
  Block:=@PPasLLMUInt8Array(aSource)^[BlockIndex*210];
  Scale:=ReadHalf(Block,208);
  for ScaleIndex:=0 to 15 do begin
   Factor:=TPasLLMInt8(Block^[192+ScaleIndex]);
   SubScales[ScaleIndex]:=Scale*Factor;
  end;

  // Reconstruct both halves of the quantized block using their group scales.
  for HalfIndex:=0 to 1 do begin
   Destination:=@aDestination^[(BlockIndex*256)+(HalfIndex*128)];
   LowOffset:=HalfIndex*64;
   HighOffset:=128+(HalfIndex*32);
   ScaleOffset:=HalfIndex*8;
   {$ifdef cpuamd64}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    for Quarter:=0 to 3 do begin
     Group.LowShift:=(Quarter shr 1)*4;
     Group.HighShift:=Quarter*2;
     ScaleIndex:=ScaleOffset+(Quarter*2);
     Group.FirstScale:=SubScales[ScaleIndex];
     Group.SecondScale:=SubScales[ScaleIndex+1];
     ExpandQ6Group(@Block^[LowOffset+((Quarter and 1)*32)],@Block^[HighOffset],@Destination^[Quarter*32],@Group);
    end;
    continue;
   end;
   {$endif}
   for Index:=0 to 31 do begin
    ScaleIndex:=ScaleOffset+(Index shr 4);
    HighByte:=Block^[HighOffset+Index];
    Value:=TPasLLMInt32((Block^[LowOffset+Index] and $f) or ((HighByte and 3) shl 4))-32;
    Destination^[Index]:=SubScales[ScaleIndex]*Value;
    Value:=TPasLLMInt32((Block^[(LowOffset+32)+Index] and $f) or (((HighByte shr 2) and 3) shl 4))-32;
    Destination^[Index+32]:=SubScales[ScaleIndex+2]*Value;
    Value:=TPasLLMInt32((Block^[LowOffset+Index] shr 4) or (((HighByte shr 4) and 3) shl 4))-32;
    Destination^[Index+64]:=SubScales[ScaleIndex+4]*Value;
    Value:=TPasLLMInt32((Block^[(LowOffset+32)+Index] shr 4) or (((HighByte shr 6) and 3) shl 4))-32;
    Destination^[Index+96]:=SubScales[ScaleIndex+6]*Value;
   end;
  end;
 end;
end;

{ TPasLLMGGUFValue }

constructor TPasLLMGGUFValue.Create;
begin
 inherited Create;
 fName:='';
 fValueType:=TPasLLMGGUFValueType.U8;
 fItemType:=TPasLLMGGUFValueType.U8;
 fCount:=0;
 fIntegerValue:=0;
 fFloatValue:=0.0;
 fStringValue:='';
 fIntegerValues:=nil;
 fFloatValues:=nil;
 fStringValues:=nil;
 fItems:=nil;
end;

destructor TPasLLMGGUFValue.Destroy;
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to length(fItems)-1 do begin
  FreeAndNil(fItems[Index]);
 end;
 fItems:=nil;
 fIntegerValues:=nil;
 fFloatValues:=nil;
 fStringValues:=nil;
 inherited Destroy;
end;

class function TPasLLMGGUFValue.IsIntegerType(const aValueType:TPasLLMGGUFValueType):Boolean;
begin
 case aValueType of
  TPasLLMGGUFValueType.U8,
  TPasLLMGGUFValueType.I8,
  TPasLLMGGUFValueType.U16,
  TPasLLMGGUFValueType.I16,
  TPasLLMGGUFValueType.U32,
  TPasLLMGGUFValueType.I32,
  TPasLLMGGUFValueType.U64,
  TPasLLMGGUFValueType.I64,
  TPasLLMGGUFValueType.Bool:begin
   result:=true;
  end;
  else begin
   result:=false;
  end;
 end;
end;

class function TPasLLMGGUFValue.IsFloatType(const aValueType:TPasLLMGGUFValueType):Boolean;
begin
 result:=(aValueType=TPasLLMGGUFValueType.F32) or (aValueType=TPasLLMGGUFValueType.F64);
end;

function TPasLLMGGUFValue.GetTypeDescription:TPasLLMUTF8String;
begin
 if fValueType=TPasLLMGGUFValueType.Arr then begin
  result:='ARRAY of '+ValueTypeNames[fItemType];
 end else begin
  result:=ValueTypeNames[fValueType];
 end;
end;

procedure TPasLLMGGUFValue.RaiseTypeMismatch(const aExpected:TPasLLMUTF8String);
begin
 raise EPasLLMGGUF.Create('Metadata value "'+fName+'" of type '+GetTypeDescription+' cannot be read as '+aExpected);
end;

function TPasLLMGGUFValue.GetIntegerItem(const aIndex:TPasLLMInt64):TPasLLMInt64;
begin
 if (aIndex<0) or (aIndex>=length(fIntegerValues)) then begin
  raise EPasLLMGGUF.Create('Integer element '+IntToStr(aIndex)+' of metadata value "'+fName+'" does not exist');
 end;
 result:=fIntegerValues[aIndex];
end;

function TPasLLMGGUFValue.GetFloatItem(const aIndex:TPasLLMInt64):TPasLLMDouble;
begin
 if (aIndex<0) or (aIndex>=length(fFloatValues)) then begin
  raise EPasLLMGGUF.Create('Floating point element '+IntToStr(aIndex)+' of metadata value "'+fName+'" does not exist');
 end;
 result:=fFloatValues[aIndex];
end;

function TPasLLMGGUFValue.GetStringItem(const aIndex:TPasLLMInt64):TPasLLMUTF8String;
begin
 if (aIndex<0) or (aIndex>=length(fStringValues)) then begin
  raise EPasLLMGGUF.Create('String element '+IntToStr(aIndex)+' of metadata value "'+fName+'" does not exist');
 end;
 result:=fStringValues[aIndex];
end;

function TPasLLMGGUFValue.GetItem(const aIndex:TPasLLMInt64):TPasLLMGGUFValue;
begin
 if (aIndex<0) or (aIndex>=length(fItems)) then begin
  raise EPasLLMGGUF.Create('Array element '+IntToStr(aIndex)+' of metadata value "'+fName+'" does not exist');
 end;
 result:=fItems[aIndex];
end;

function TPasLLMGGUFValue.AsInteger:TPasLLMInt64;
begin
 if not IsIntegerType(fValueType) then begin
  RaiseTypeMismatch('an integer');
 end;
 result:=fIntegerValue;
end;

function TPasLLMGGUFValue.AsFloat:TPasLLMDouble;
begin
 if IsFloatType(fValueType) then begin
  result:=fFloatValue;
 end else if fValueType=TPasLLMGGUFValueType.U64 then begin
  result:=TPasLLMUInt64(fIntegerValue);
 end else if IsIntegerType(fValueType) then begin
  result:=fIntegerValue;
 end else begin
  RaiseTypeMismatch('a floating point number');
  result:=0.0;
 end;
end;

function TPasLLMGGUFValue.AsBoolean:Boolean;
begin
 if not IsIntegerType(fValueType) then begin
  RaiseTypeMismatch('a boolean');
 end;
 result:=fIntegerValue<>0;
end;

function TPasLLMGGUFValue.AsString:TPasLLMUTF8String;
begin
 if fValueType<>TPasLLMGGUFValueType.Str then begin
  RaiseTypeMismatch('a string');
 end;
 result:=fStringValue;
end;

function TPasLLMGGUFValue.AsIntegerArray:TPasLLMGGUFInt64DynamicArray;
begin
 if not ((fValueType=TPasLLMGGUFValueType.Arr) and IsIntegerType(fItemType)) then begin
  RaiseTypeMismatch('an integer array');
 end;
 result:=Copy(fIntegerValues);
end;

function TPasLLMGGUFValue.AsFloatArray:TPasLLMGGUFDoubleDynamicArray;
var Index:TPasLLMSizeInt;
begin
 result:=nil;
 if fValueType<>TPasLLMGGUFValueType.Arr then begin
  RaiseTypeMismatch('a floating point array');
 end;
 if IsFloatType(fItemType) then begin
  result:=Copy(fFloatValues);
 end else if fItemType=TPasLLMGGUFValueType.U64 then begin
  SetLength(result,length(fIntegerValues));
  for Index:=0 to length(fIntegerValues)-1 do begin
   result[Index]:=TPasLLMUInt64(fIntegerValues[Index]);
  end;
 end else if IsIntegerType(fItemType) then begin
  SetLength(result,length(fIntegerValues));
  for Index:=0 to length(fIntegerValues)-1 do begin
   result[Index]:=fIntegerValues[Index];
  end;
 end else begin
  RaiseTypeMismatch('a floating point array');
 end;
end;

function TPasLLMGGUFValue.AsStringArray:TPasLLMUTF8StringDynamicArray;
begin
 if not ((fValueType=TPasLLMGGUFValueType.Arr) and (fItemType=TPasLLMGGUFValueType.Str)) then begin
  RaiseTypeMismatch('a string array');
 end;
 result:=Copy(fStringValues);
end;

function TPasLLMGGUFValue.GetDescription(const aMaximumItems:TPasLLMInt32):TPasLLMUTF8String;
const MaximumTextLength=96;
var CountShown:TPasLLMInt64;
    Index:TPasLLMSizeInt;
begin
 case fValueType of
  TPasLLMGGUFValueType.Bool:begin
   if fIntegerValue<>0 then begin
    result:='true';
   end else begin
    result:='false';
   end;
  end;
  TPasLLMGGUFValueType.U64:begin
   result:=UIntToStr(TPasLLMUInt64(fIntegerValue));
  end;
  TPasLLMGGUFValueType.F32,
  TPasLLMGGUFValueType.F64:begin
   result:=FloatToStr(fFloatValue);
  end;
  TPasLLMGGUFValueType.Str:begin
   result:=QuoteText(fStringValue,MaximumTextLength);
  end;
  TPasLLMGGUFValueType.Arr:begin
   result:='['+IntToStr(fCount)+'] [';
   CountShown:=fCount;
   if CountShown>aMaximumItems then begin
    CountShown:=aMaximumItems;
   end;

   // Format the requested prefix of the array.
   for Index:=0 to CountShown-1 do begin
    if Index>0 then begin
     result:=result+', ';
    end;

    // Render the element using its declared GGUF type.
    case fItemType of
     TPasLLMGGUFValueType.Bool:begin
      if fIntegerValues[Index]<>0 then begin
       result:=result+'true';
      end else begin
       result:=result+'false';
      end;
     end;
     TPasLLMGGUFValueType.U64:begin
      result:=result+UIntToStr(TPasLLMUInt64(fIntegerValues[Index]));
     end;
     TPasLLMGGUFValueType.F32,
     TPasLLMGGUFValueType.F64:begin
      result:=result+FloatToStr(fFloatValues[Index]);
     end;
     TPasLLMGGUFValueType.Str:begin
      result:=result+QuoteText(fStringValues[Index],MaximumTextLength);
     end;
     TPasLLMGGUFValueType.Arr:begin
      result:=result+fItems[Index].GetDescription(aMaximumItems);
     end;
     else begin
      // The signed and the smaller unsigned integer types
      result:=result+IntToStr(fIntegerValues[Index]);
     end;
    end;
   end;
   if CountShown<fCount then begin
    result:=result+', ...';
   end;
   result:=result+']';
  end;
  else begin
   // The signed and the smaller unsigned integer types
   result:=IntToStr(fIntegerValue);
  end;
 end;
end;

{ TPasLLMGGUFNameIndex }

constructor TPasLLMGGUFNameIndex.Create;
begin
 inherited Create;
 fNames:=nil;
 fCount:=0;
 fSlots:=nil;
 fMask:=-1;
end;

destructor TPasLLMGGUFNameIndex.Destroy;
begin
 Clear;
 inherited Destroy;
end;

// FNV-1a over the bytes of the name
class function TPasLLMGGUFNameIndex.HashName(const aName:TPasLLMUTF8String):TPasLLMUInt32;
var Index:TPasLLMSizeInt;
begin
 result:=TPasLLMUInt32($811c9dc5);
 for Index:=1 to length(aName) do begin
  result:=(result xor TPasLLMUInt8(aName[Index]))*TPasLLMUInt32($01000193);
 end;
end;

// Returns the slot holding the name, or the free slot where it belongs; the table always has free slots
function TPasLLMGGUFNameIndex.FindSlot(const aName:TPasLLMUTF8String):TPasLLMInt32;
begin
 result:=TPasLLMInt32(HashName(aName) and TPasLLMUInt32(fMask));
 while (fSlots[result]>=0) and (fNames[fSlots[result]]<>aName) do begin
  result:=(result+1) and fMask;
 end;
end;

procedure TPasLLMGGUFNameIndex.Grow;
var Size,Index,Slot:TPasLLMInt32;
begin
 Size:=length(fSlots)*2;
 if Size<64 then begin
  Size:=64;
 end;
 fSlots:=nil;
 SetLength(fSlots,Size);
 fMask:=Size-1;
 for Slot:=0 to Size-1 do begin
  fSlots[Slot]:=-1;
 end;

 // Reinsert the existing names under the new slot mask.
 for Index:=0 to fCount-1 do begin
  fSlots[FindSlot(fNames[Index])]:=Index;
 end;
end;

procedure TPasLLMGGUFNameIndex.Clear;
begin
 fNames:=nil;
 fCount:=0;
 fSlots:=nil;
 fMask:=-1;
end;

// Adds a name and returns its index, or -1 if the name exists already
function TPasLLMGGUFNameIndex.Add(const aName:TPasLLMUTF8String):TPasLLMInt32;
var Slot:TPasLLMInt32;
begin
 if (fCount*2)>=length(fSlots) then begin
  Grow;
 end;

 // Probe the hash table for the requested metadata name.
 Slot:=FindSlot(aName);
 if fSlots[Slot]>=0 then begin
  result:=-1;
 end else begin
  if length(fNames)<=fCount then begin
   SetLength(fNames,(fCount*2)+16);
  end;
  result:=fCount;
  fNames[result]:=aName;
  fSlots[Slot]:=result;
  inc(fCount);
 end;
end;

function TPasLLMGGUFNameIndex.IndexOf(const aName:TPasLLMUTF8String):TPasLLMInt32;
begin
 if fCount=0 then begin
  result:=-1;
 end else begin
  result:=fSlots[FindSlot(aName)];
 end;
end;

{ TPasLLMGGUFTensor }

constructor TPasLLMGGUFTensor.Create(const aGGUF:TPasLLMGGUF);
begin
 inherited Create;
 fGGUF:=aGGUF;
 fName:='';
 fDimensions:=nil;
 fTypeID:=0;
 fGGMLType:=TPasLLMGGMLType.Unknown;
 fDataOffset:=0;
 fDataSize:=-1;
 fCountElements:=0;
end;

destructor TPasLLMGGUFTensor.Destroy;
begin
 fDimensions:=nil;
 inherited Destroy;
end;

function TPasLLMGGUFTensor.GetCountDimensions:TPasLLMInt32;
begin
 result:=length(fDimensions);
end;

function TPasLLMGGUFTensor.GetDataPosition:TPasLLMInt64;
begin
 result:=fGGUF.fDataStart+fDataOffset;
end;

function TPasLLMGGUFTensor.GetTypeName:TPasLLMUTF8String;
begin
 if fGGMLType=TPasLLMGGMLType.Unknown then begin
  result:='type '+IntToStr(fTypeID);
 end else begin
  result:=GGMLTypeTraits[fGGMLType].Name;
 end;
end;

// Return the immutable tensor bytes from a mapped file or a memory stream.
function TPasLLMGGUFTensor.GetDataPointer:Pointer;
begin
 if assigned(fGGUF.fMappedFile) then begin
  result:=pointer(TPasLLMPtrUInt(fGGUF.fMappedFile)+TPasLLMPtrUInt(GetDataPosition));
 end else if assigned(fGGUF.fStream) and (fGGUF.fStream is TCustomMemoryStream) then begin
  result:=Pointer(TPasLLMPtrUInt(TPasLLMPtrUInt(TCustomMemoryStream(fGGUF.fStream).Memory)+TPasLLMPtrUInt(GetDataPosition)));
 end else begin
  result:=nil;
 end;
end;

procedure TPasLLMGGUFTensor.ReadDataRange(const aOffset,aSize:TPasLLMInt64;const aDestination:Pointer);
begin
 if fDataSize<0 then begin
  raise EPasLLMGGUF.Create('Tensor "'+fName+'" has the unsupported '+GetTypeName+' with unknown data size');
 end;
 if (aOffset<0) or (aSize<0) or (aOffset>fDataSize) or (aSize>(fDataSize-aOffset)) then begin
  raise EPasLLMGGUF.Create('Byte range '+IntToStr(aOffset)+'+'+IntToStr(aSize)+' is outside of tensor "'+fName+'"');
 end;
 if aSize>0 then begin
  fGGUF.ReadStreamData(GetDataPosition+aOffset,aSize,aDestination);
 end;
end;

procedure TPasLLMGGUFTensor.ReadData(const aDestination:Pointer);
begin
 ReadDataRange(0,fDataSize,aDestination);
end;

// Read just the blocks covering the requested slice, including a partial first or last block.
function TPasLLMGGUFTensor.ReadAsFloats(const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray;
var Elements,Bytes,Skip:TPasLLMInt32;
    Blocks:TPasLLMInt64;
    Raw:TPasLLMUInt8DynamicArray;
    Values:TPasLLMFloatDynamicArray;
begin

 if (aFirst<0) or (aCount<0) or (aFirst>fCountElements) or (aCount>(fCountElements-aFirst)) then begin
  raise EPasLLMGGUF.Create('Invalid GGUF tensor slice for '+fName);
 end;
 if not TPasLLMGGUF.CanDequantize(fGGMLType) then begin
  raise EPasLLMGGUF.Create('Unsupported GGUF tensor type '+TypeName+' for '+fName);
 end;
 if aCount=0 then begin
  result:=nil;
  exit;
 end;

 Elements:=TPasLLMGGUF.GGMLTypeBlockSize(fGGMLType);
 Bytes:=TPasLLMGGUF.GGMLTypeSize(fGGMLType);
 Skip:=aFirst mod Elements;
 Blocks:=1+(((aCount-1)+Skip) div Elements);
 if (Blocks>((High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) div Elements)) or
    (Blocks>(High(TPasLLMSizeInt) div Bytes)) then begin
  raise EPasLLMGGUF.Create('GGUF tensor slice exceeds addressable memory');
 end;

 SetLength(Raw,Blocks*Bytes);
 ReadDataRange((aFirst div Elements)*Bytes,length(Raw),@Raw[0]);
 SetLength(Values,Blocks*Elements);
 TPasLLMGGUF.Dequantize(fGGMLType,@Raw[0],@Values[0],length(Values));
 if (Skip=0) and (aCount=length(Values)) then begin
  result:=Values;
 end else begin
  result:=copy(Values,Skip,aCount);
 end;

end;

// Read the full tensor with bounded quantized input buffers.
function TPasLLMGGUFTensor.ReadAsFloats:TPasLLMFloatDynamicArray;
var BlockSize,TypeSize:TPasLLMInt32;
    CountBlocks,BlocksPerChunk,BlockIndex,ChunkBlocks:TPasLLMInt64;
    Buffer:TPasLLMUInt8DynamicArray;
begin

 result:=nil;

 if not TPasLLMGGUF.CanDequantize(fGGMLType) then begin
  raise EPasLLMGGUF.Create('Tensor "'+fName+'" has the ggml type '+GetTypeName+', which cannot be dequantized');
 end;

 if fCountElements>(High(TPasLLMSizeInt) div SizeOf(TPasLLMFloat)) then begin
  raise EPasLLMGGUF.Create('GGUF tensor exceeds addressable floating-point memory: '+fName);
 end;
 SetLength(result,fCountElements);
 if fCountElements=0 then begin
  exit;
 end;

 // Single precision data needs no conversion
 if fGGMLType=TPasLLMGGMLType.F32 then begin
  ReadData(@result[0]);
  exit;
 end;

 BlockSize:=GGMLTypeTraits[fGGMLType].BlockSize;
 TypeSize:=GGMLTypeTraits[fGGMLType].TypeSize;
 CountBlocks:=fCountElements div BlockSize;
 BlocksPerChunk:=DequantizationChunkSize div TypeSize;
 if BlocksPerChunk>CountBlocks then begin
  BlocksPerChunk:=CountBlocks;
 end;

 Buffer:=nil;
 try
  SetLength(Buffer,BlocksPerChunk*TypeSize);
  BlockIndex:=0;
  while BlockIndex<CountBlocks do begin
   ChunkBlocks:=CountBlocks-BlockIndex;
   if ChunkBlocks>BlocksPerChunk then begin
    ChunkBlocks:=BlocksPerChunk;
   end;
   ReadDataRange(BlockIndex*TypeSize,ChunkBlocks*TypeSize,@Buffer[0]);
   TPasLLMGGUF.Dequantize(fGGMLType,@Buffer[0],@result[BlockIndex*BlockSize],ChunkBlocks*BlockSize);
   inc(BlockIndex,ChunkBlocks);
  end;
 finally
  Buffer:=nil;
 end;

end;

{ TPasLLMGGUF }

constructor TPasLLMGGUF.Create;
begin
 inherited Create;
 fFileName:='';
 fStream:=nil;
 fOwnsStream:=false;
 fStreamSize:=0;
 fVersion:=0;
 fAlignment:=DefaultAlignment;
 fDataStart:=0;
 fKeys:=TPasLLMGGUFNameIndex.Create;
 fValues:=nil;
 fTensorNames:=TPasLLMGGUFNameIndex.Create;
 fTensors:=nil;
 fCount:=0;
 fHeaderBuffer:=nil;
 fHeaderBufferStart:=0;
 fHeaderBufferFill:=0;
 fHeaderBufferPosition:=0;
end;

destructor TPasLLMGGUF.Destroy;
begin
 Clear;
 FreeAndNil(fKeys);
 FreeAndNil(fTensorNames);
 inherited Destroy;
end;

class function TPasLLMGGUF.GGMLTypeFromID(const aTypeID:TPasLLMUInt32):TPasLLMGGMLType;
begin
 if aTypeID<TPasLLMUInt32(ord(TPasLLMGGMLType.Unknown)) then begin
  result:=TPasLLMGGMLType(aTypeID);
 end else begin
  result:=TPasLLMGGMLType.Unknown;
 end;
end;

class function TPasLLMGGUF.GGMLTypeName(const aGGMLType:TPasLLMGGMLType):TPasLLMUTF8String;
begin
 result:=GGMLTypeTraits[aGGMLType].Name;
end;

class function TPasLLMGGUF.GGMLTypeBlockSize(const aGGMLType:TPasLLMGGMLType):TPasLLMInt32;
begin
 result:=GGMLTypeTraits[aGGMLType].BlockSize;
end;

class function TPasLLMGGUF.GGMLTypeSize(const aGGMLType:TPasLLMGGMLType):TPasLLMInt32;
begin
 result:=GGMLTypeTraits[aGGMLType].TypeSize;
end;

class function TPasLLMGGUF.CanDequantize(const aGGMLType:TPasLLMGGMLType):Boolean;
begin
 case aGGMLType of
  TPasLLMGGMLType.F32,
  TPasLLMGGMLType.F16,
  TPasLLMGGMLType.BF16,
  TPasLLMGGMLType.Q4_0,
  TPasLLMGGMLType.Q4_1,
  TPasLLMGGMLType.Q5_0,
  TPasLLMGGMLType.Q5_1,
  TPasLLMGGMLType.Q8_0,
  TPasLLMGGMLType.Q2_K,
  TPasLLMGGMLType.Q3_K,
  TPasLLMGGMLType.Q4_K,
  TPasLLMGGMLType.Q5_K,
  TPasLLMGGMLType.Q6_K,
  TPasLLMGGMLType.IQ2_XXS,
  TPasLLMGGMLType.IQ2_XS,
  TPasLLMGGMLType.IQ3_XXS,
  TPasLLMGGMLType.IQ4_NL,
  TPasLLMGGMLType.IQ3_S,
  TPasLLMGGMLType.IQ2_S,
  TPasLLMGGMLType.IQ4_XS,
  TPasLLMGGMLType.IQ1_M,
  TPasLLMGGMLType.Q2_0,
  TPasLLMGGMLType.NVFP4,
  TPasLLMGGMLType.MXFP4:begin
   result:=true;
  end;
  else begin
   result:=false;
  end;
 end;
end;

// Both tables are immutable after unit initialization.
type TPasLLMFP4Scales=array[0..255] of TPasLLMFloat;

var ScalesE4M3,ScalesE8M0:TPasLLMFP4Scales;

// The unsigned E4M3 scale reserves $7f. Subnormal codes have no implicit leading bit.
procedure InitializeFP4Scales;
var Code:TPasLLMInt32;
    Bits:TPasLLMUInt32;
begin
 for Code:=0 to 255 do begin
  if Code=$7f then begin
   ScalesE4M3[Code]:=0.0;
  end else if (Code and $78)=0 then begin
   ScalesE4M3[Code]:=(Code and 7)/512.0;
  end else begin
   ScalesE4M3[Code]:=Ldexp(TPasLLMDouble(8+(Code and 7)),((Code shr 3) and 15)-10);
  end;
  if Code=0 then begin
   Bits:=$00400000;
  end else begin
   Bits:=TPasLLMUInt32(Code) shl 23;
  end;
  Move(Bits,ScalesE8M0[Code],SizeOf(Bits));
 end;
end;

// Unsigned group scale of an NVFP4 block.
function PasLLMScaleE4M3(const aCode:TPasLLMUInt8):TPasLLMFloat;
begin
 result:=ScalesE4M3[aCode];
end;

// Power of two of an MXFP4 block, including the subnormal value at code zero.
function PasLLMScaleE8M0(const aCode:TPasLLMUInt8):TPasLLMFloat;
begin
 result:=ScalesE8M0[aCode];
end;

// Dequantizes aCount values, a multiple of the block size of the type, from aSource into aDestination
// The two FP4 encodings differ in the group size and scale representation.
procedure DequantizeFP4(const aSource:pointer;const aDestination:PPasLLMFloatArray;const aBlocks:TPasLLMSizeInt;const aNV:boolean);
const Levels:array[0..15] of TPasLLMFloat=(0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0);
var Block:PPasLLMUInt8;
    Index,Group,Lane,ScaleCode,Code,Groups,HalfWidth:TPasLLMSizeInt;
    Scale:TPasLLMFloat;
    Target:PPasLLMFloat;
begin

 Block:=aSource;
 Target:=pointer(aDestination);
 if aNV then begin
  Groups:=4;
  HalfWidth:=8;
 end else begin
  Groups:=1;
  HalfWidth:=16;
 end;

 for Index:=0 to aBlocks-1 do begin
  for Group:=0 to Groups-1 do begin

   ScaleCode:=PPasLLMUInt8Array(Block)^[Group];
   if aNV then begin
    Scale:=PasLLMScaleE4M3(ScaleCode);
   end else begin
    Scale:=PasLLMScaleE8M0(ScaleCode);
   end;

   for Lane:=0 to HalfWidth-1 do begin
    Code:=PPasLLMUInt8Array(Block)^[(Groups+(Group*HalfWidth))+Lane];
    PPasLLMFloatArray(Target)^[Lane]:=Scale*Levels[Code and 15];
    PPasLLMFloatArray(Target)^[HalfWidth+Lane]:=Scale*Levels[Code shr 4];
   end;
   inc(Target,HalfWidth*2);

  end;
  inc(Block,Groups*(HalfWidth+1));
 end;

end;

class procedure TPasLLMGGUF.Dequantize(const aGGMLType:TPasLLMGGMLType;const aSource:Pointer;const aDestination:PPasLLMFloatArray;const aCount:TPasLLMSizeInt);
var BlockSize,CountBlocks:TPasLLMSizeInt;
begin
 if not CanDequantize(aGGMLType) then begin
  raise EPasLLMGGUF.Create('The ggml type '+GGMLTypeTraits[aGGMLType].Name+' cannot be dequantized');
 end;

 // Determine the compressed block size for this tensor type.
 BlockSize:=GGMLTypeTraits[aGGMLType].BlockSize;
 if (aCount mod BlockSize)<>0 then begin
  raise EPasLLMGGUF.Create(IntToStr(aCount)+' values are no whole number of '+GGMLTypeTraits[aGGMLType].Name+' blocks');
 end;
 CountBlocks:=aCount div BlockSize;
 if CountBlocks<=0 then begin
  exit;
 end;

 // Select the decoder for the tensor's block format.
 case aGGMLType of
  TPasLLMGGMLType.F32:begin
   Move(aSource^,aDestination^,aCount*SizeOf(TPasLLMFloat));
  end;
  TPasLLMGGMLType.F16:begin
   DequantizeF16(aSource,aDestination,aCount);
  end;
  TPasLLMGGMLType.BF16:begin
   DequantizeBF16(aSource,aDestination,aCount);
  end;
  TPasLLMGGMLType.Q4_0:begin
   DequantizeQ4_0(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.Q4_1:begin
   DequantizeQ4_1(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.Q5_0:begin
   DequantizeQ5_0(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.Q5_1:begin
   DequantizeQ5_1(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.Q8_0:begin
   DequantizeQ8_0(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.Q2_K:begin
   DequantizeQ2_K(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.Q3_K:begin
   DequantizeQ3_K(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.Q4_K:begin
   DequantizeQ4_K(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.Q5_K:begin
   DequantizeQ5_K(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.Q6_K:begin
   DequantizeQ6_K(aSource,aDestination,CountBlocks);
  end;
  TPasLLMGGMLType.MXFP4,TPasLLMGGMLType.NVFP4:begin
   DequantizeFP4(aSource,aDestination,CountBlocks,aGGMLType=TPasLLMGGMLType.NVFP4);
  end;
  TPasLLMGGMLType.IQ2_XXS,TPasLLMGGMLType.IQ2_XS,TPasLLMGGMLType.IQ3_XXS,TPasLLMGGMLType.IQ4_NL,TPasLLMGGMLType.IQ3_S,
  TPasLLMGGMLType.IQ2_S,TPasLLMGGMLType.IQ4_XS,TPasLLMGGMLType.IQ1_M,TPasLLMGGMLType.Q2_0:begin
   PasLLMDequantizeImportance(aGGMLType,aSource,aDestination,CountBlocks);
  end;
  else begin
  end;
 end;
end;

class function TPasLLMGGUF.ValueTypeName(const aValueType:TPasLLMGGUFValueType):TPasLLMUTF8String;
begin
 result:=ValueTypeNames[aValueType];
end;

function TPasLLMGGUF.GetKeyCount:TPasLLMInt32;
begin
 result:=fKeys.fCount;
end;

function TPasLLMGGUF.GetKey(const aIndex:TPasLLMInt32):TPasLLMUTF8String;
begin
 if (aIndex>=0) and (aIndex<fKeys.fCount) then begin
  result:=fKeys.fNames[aIndex];
 end else begin
  result:='';
 end;
end;

function TPasLLMGGUF.GetValue(const aIndex:TPasLLMInt32):TPasLLMGGUFValue;
begin
 if (aIndex>=0) and (aIndex<fKeys.fCount) then begin
  result:=fValues[aIndex];
 end else begin
  result:=nil;
 end;
end;

function TPasLLMGGUF.GetTensor(const aIndex:TPasLLMInt32):TPasLLMGGUFTensor;
begin
 if (aIndex>=0) and (aIndex<fCount) then begin
  result:=fTensors[aIndex];
 end else begin
  result:=nil;
 end;
end;

function TPasLLMGGUF.GetCheckedTensor(const aIndex:TPasLLMInt32):TPasLLMGGUFTensor;
begin
 if (aIndex<0) or (aIndex>=fCount) then begin
  raise EPasLLMGGUF.Create('Tensor index '+IntToStr(aIndex)+' is out of range');
 end;
 result:=fTensors[aIndex];
end;

function TPasLLMGGUF.GetHeaderPosition:TPasLLMInt64;
begin
 result:=fHeaderBufferStart+fHeaderBufferPosition;
end;

function TPasLLMGGUF.GetHeaderRemaining:TPasLLMInt64;
begin
 result:=fStreamSize-GetHeaderPosition;
end;

procedure TPasLLMGGUF.FillHeaderBuffer;
var Position,Size:TPasLLMInt64;
begin
 Position:=fHeaderBufferStart+fHeaderBufferFill;
 Size:=fStreamSize-Position;
 if Size<=0 then begin
  raise EPasLLMGGUF.Create('Unexpected end of file in the GGUF header');
 end;

 // Limit the next header refill to the configured buffer size.
 if Size>HeaderBufferSize then begin
  Size:=HeaderBufferSize;
 end;
 if length(fHeaderBuffer)<HeaderBufferSize then begin
  SetLength(fHeaderBuffer,HeaderBufferSize);
 end;
 fStream.Seek(Position,soBeginning);
 fStream.ReadBuffer(fHeaderBuffer[0],Size);
 fHeaderBufferStart:=Position;
 fHeaderBufferFill:=Size;
 fHeaderBufferPosition:=0;
end;

procedure TPasLLMGGUF.ReadHeader(const aDestination:Pointer;const aSize:TPasLLMInt64);
var Destination:PPasLLMUInt8;
    Remaining,Available:TPasLLMInt64;
begin
 Destination:=aDestination;
 Remaining:=aSize;
 while Remaining>0 do begin
  Available:=fHeaderBufferFill-fHeaderBufferPosition;
  if Available<=0 then begin
   FillHeaderBuffer;
   Available:=fHeaderBufferFill;
  end;
  if Available>Remaining then begin
   Available:=Remaining;
  end;
  Move(fHeaderBuffer[fHeaderBufferPosition],Destination^,Available);
  inc(Destination,Available);
  inc(fHeaderBufferPosition,Available);
  dec(Remaining,Available);
 end;
end;

function TPasLLMGGUF.ReadHeaderUInt32:TPasLLMUInt32;
begin
 result:=0;
 ReadHeader(@result,SizeOf(TPasLLMUInt32));
end;

function TPasLLMGGUF.ReadHeaderUInt64:TPasLLMUInt64;
begin
 result:=0;
 ReadHeader(@result,SizeOf(TPasLLMUInt64));
end;

// Reads an element count and checks that this many elements of at least aMinimumItemSize bytes fit into the rest of the
// file, so that a damaged count cannot trigger a huge allocation
function TPasLLMGGUF.ReadHeaderCount(const aMinimumItemSize:TPasLLMInt64;const aWhat:TPasLLMUTF8String):TPasLLMInt64;
var CountValue:TPasLLMUInt64;
begin
 CountValue:=ReadHeaderUInt64;
 if CountValue>(TPasLLMUInt64(GetHeaderRemaining) div TPasLLMUInt64(aMinimumItemSize)) then begin
  raise EPasLLMGGUF.Create('Invalid '+aWhat+' count '+UIntToStr(CountValue)+' at position '+IntToStr(GetHeaderPosition-8)+' of the GGUF header');
 end;
 result:=CountValue;
end;

function TPasLLMGGUF.ReadHeaderString:TPasLLMUTF8String;
var StringLength:TPasLLMUInt64;
begin
 result:='';
 StringLength:=ReadHeaderUInt64;
 if (StringLength>TPasLLMUInt64(MaximumStringLength)) or (StringLength>TPasLLMUInt64(GetHeaderRemaining)) then begin
  raise EPasLLMGGUF.Create('Invalid string length '+UIntToStr(StringLength)+' at position '+IntToStr(GetHeaderPosition-8)+' of the GGUF header');
 end;
 if StringLength>0 then begin
  SetLength(result,StringLength);
  ReadHeader(@result[1],StringLength);
 end;
end;

function TPasLLMGGUF.ReadHeaderValueType:TPasLLMGGUFValueType;
var TypeID:TPasLLMUInt32;
begin
 TypeID:=ReadHeaderUInt32;
 if TypeID>TPasLLMUInt32(ord(High(TPasLLMGGUFValueType))) then begin
  raise EPasLLMGGUF.Create('Invalid metadata value type '+UIntToStr(TypeID)+' at position '+IntToStr(GetHeaderPosition-4)+' of the GGUF header');
 end;
 result:=TPasLLMGGUFValueType(TypeID);
end;

function TPasLLMGGUF.ReadHeaderInteger(const aValueType:TPasLLMGGUFValueType):TPasLLMInt64;
var UInt8Value:TPasLLMUInt8;
    Int8Value:TPasLLMInt8;
    UInt16Value:TPasLLMUInt16;
    Int16Value:TPasLLMInt16;
    UInt32Value:TPasLLMUInt32;
    Int32Value:TPasLLMInt32;
begin
 case aValueType of
  TPasLLMGGUFValueType.U8:begin
   UInt8Value:=0;
   ReadHeader(@UInt8Value,SizeOf(TPasLLMUInt8));
   result:=UInt8Value;
  end;
  TPasLLMGGUFValueType.I8:begin
   Int8Value:=0;
   ReadHeader(@Int8Value,SizeOf(TPasLLMInt8));
   result:=Int8Value;
  end;
  TPasLLMGGUFValueType.U16:begin
   UInt16Value:=0;
   ReadHeader(@UInt16Value,SizeOf(TPasLLMUInt16));
   result:=UInt16Value;
  end;
  TPasLLMGGUFValueType.I16:begin
   Int16Value:=0;
   ReadHeader(@Int16Value,SizeOf(TPasLLMInt16));
   result:=Int16Value;
  end;
  TPasLLMGGUFValueType.U32:begin
   UInt32Value:=0;
   ReadHeader(@UInt32Value,SizeOf(TPasLLMUInt32));
   result:=UInt32Value;
  end;
  TPasLLMGGUFValueType.I32:begin
   Int32Value:=0;
   ReadHeader(@Int32Value,SizeOf(TPasLLMInt32));
   result:=Int32Value;
  end;
  TPasLLMGGUFValueType.U64,
  TPasLLMGGUFValueType.I64:begin
   result:=0;
   ReadHeader(@result,SizeOf(TPasLLMInt64));
  end;
  TPasLLMGGUFValueType.Bool:begin
   // A single byte, every value other than zero counts as true
   UInt8Value:=0;
   ReadHeader(@UInt8Value,SizeOf(TPasLLMUInt8));
   if UInt8Value<>0 then begin
    result:=1;
   end else begin
    result:=0;
   end;
  end;
  else begin
   raise EPasLLMGGUF.Create('Metadata value type '+ValueTypeNames[aValueType]+' is not an integer type');
  end;
 end;
end;

function TPasLLMGGUF.ReadHeaderFloat(const aValueType:TPasLLMGGUFValueType):TPasLLMDouble;
var SingleValue:TPasLLMFloat;
begin
 case aValueType of
  TPasLLMGGUFValueType.F32:begin
   SingleValue:=0.0;
   ReadHeader(@SingleValue,SizeOf(TPasLLMFloat));
   result:=SingleValue;
  end;
  TPasLLMGGUFValueType.F64:begin
   result:=0.0;
   ReadHeader(@result,SizeOf(TPasLLMDouble));
  end;
  else begin
   raise EPasLLMGGUF.Create('Metadata value type '+ValueTypeNames[aValueType]+' is not a floating point type');
  end;
 end;
end;

procedure TPasLLMGGUF.ReadHeaderValue(const aValue:TPasLLMGGUFValue;const aValueType:TPasLLMGGUFValueType;const aDepth:TPasLLMInt32);
var ItemType:TPasLLMGGUFValueType;
    CountItems:TPasLLMInt64;
    Index,ItemSize:TPasLLMSizeInt;
    Item:TPasLLMGGUFValue;
begin
 aValue.fValueType:=aValueType;
 case aValueType of
  TPasLLMGGUFValueType.F32,
  TPasLLMGGUFValueType.F64:begin
   aValue.fFloatValue:=ReadHeaderFloat(aValueType);
  end;
  TPasLLMGGUFValueType.Str:begin
   aValue.fStringValue:=ReadHeaderString;
  end;
  TPasLLMGGUFValueType.Arr:begin

   if aDepth>=MaximumNestingDepth then begin
    raise EPasLLMGGUF.Create('Metadata value "'+aValue.fName+'" nests arrays deeper than '+IntToStr(MaximumNestingDepth)+' levels');
   end;

   // Element type and count, then the elements without type codes of their own
   ItemType:=ReadHeaderValueType;
   CountItems:=ReadHeaderCount(ValueTypeMinimumSizes[ItemType],'array element');

   // In memory each element occupies a pointer, a Double or an Int64, regardless of its wire size.
   if ItemType in [TPasLLMGGUFValueType.Str,TPasLLMGGUFValueType.Arr] then begin
    ItemSize:=SizeOf(Pointer);
   end else begin
    ItemSize:=SizeOf(TPasLLMInt64);
   end;
   if CountItems>(High(TPasLLMSizeInt) div ItemSize) then begin
    raise EPasLLMGGUF.Create('Metadata array "'+aValue.fName+'" exceeds addressable memory');
   end;

   aValue.fItemType:=ItemType;
   aValue.fCount:=CountItems;
   case ItemType of
    TPasLLMGGUFValueType.F32,
    TPasLLMGGUFValueType.F64:begin
     SetLength(aValue.fFloatValues,CountItems);
     for Index:=0 to CountItems-1 do begin
      aValue.fFloatValues[Index]:=ReadHeaderFloat(ItemType);
     end;
    end;
    TPasLLMGGUFValueType.Str:begin
     SetLength(aValue.fStringValues,CountItems);
     for Index:=0 to CountItems-1 do begin
      aValue.fStringValues[Index]:=ReadHeaderString;
     end;
    end;
    TPasLLMGGUFValueType.Arr:begin
     SetLength(aValue.fItems,CountItems);
     for Index:=0 to CountItems-1 do begin
      Item:=TPasLLMGGUFValue.Create;
      aValue.fItems[Index]:=Item;
      Item.fName:=aValue.fName+'['+IntToStr(Index)+']';
      ReadHeaderValue(Item,TPasLLMGGUFValueType.Arr,aDepth+1);
     end;
    end;
    else begin
     // The integer types and booleans
     SetLength(aValue.fIntegerValues,CountItems);
     for Index:=0 to CountItems-1 do begin
      aValue.fIntegerValues[Index]:=ReadHeaderInteger(ItemType);
     end;
    end;
   end;

  end;
  else begin
   // The integer types and booleans
   aValue.fIntegerValue:=ReadHeaderInteger(aValueType);
  end;
 end;
end;

procedure TPasLLMGGUF.ReadHeaderTensorInfo(const aTensor:TPasLLMGGUFTensor);
var CountDimensions,DimensionIndex:TPasLLMInt32;
    Dimension:TPasLLMUInt64;
    Traits:PPasLLMGGMLTypeTraits;
    FirstDimension,CountBlocks:TPasLLMInt64;
begin

 // Name, dimensions, type code and offset
 aTensor.fName:=ReadHeaderString;
 CountDimensions:=ReadHeaderUInt32;
 if (CountDimensions<0) or (CountDimensions>MaximumDimensions) then begin
  raise EPasLLMGGUF.Create('Tensor "'+aTensor.fName+'" has '+IntToStr(CountDimensions)+' dimensions, at most '+IntToStr(MaximumDimensions)+' are allowed');
 end;
 SetLength(aTensor.fDimensions,CountDimensions);
 aTensor.fCountElements:=1;
 for DimensionIndex:=0 to CountDimensions-1 do begin
  Dimension:=ReadHeaderUInt64;
  if (Dimension>TPasLLMUInt64(High(TPasLLMInt64))) or
     ((Dimension<>0) and (TPasLLMUInt64(aTensor.fCountElements)>(TPasLLMUInt64(High(TPasLLMInt64)) div Dimension))) then begin
   raise EPasLLMGGUF.Create('Tensor "'+aTensor.fName+'" has invalid dimensions');
  end;
  aTensor.fDimensions[DimensionIndex]:=Dimension;
  aTensor.fCountElements:=aTensor.fCountElements*TPasLLMInt64(Dimension);
 end;
 aTensor.fTypeID:=ReadHeaderUInt32;
 aTensor.fGGMLType:=GGMLTypeFromID(aTensor.fTypeID);
 aTensor.fDataOffset:=ReadHeaderUInt64;
 if aTensor.fDataOffset<0 then begin
  raise EPasLLMGGUF.Create('Tensor "'+aTensor.fName+'" has an invalid data offset');
 end;

 // Data size from the block layout, rows must hold whole blocks
 Traits:=@GGMLTypeTraits[aTensor.fGGMLType];
 if Traits^.BlockSize>0 then begin
  if CountDimensions>0 then begin
   FirstDimension:=aTensor.fDimensions[0];
  end else begin
   FirstDimension:=1;
  end;
  if (FirstDimension mod Traits^.BlockSize)<>0 then begin
   raise EPasLLMGGUF.Create('Tensor "'+aTensor.fName+'" has rows of '+IntToStr(FirstDimension)+' values, which is no multiple of the '+Traits^.Name+' block size '+IntToStr(Traits^.BlockSize));
  end;
  CountBlocks:=aTensor.fCountElements div Traits^.BlockSize;
  if CountBlocks>(High(TPasLLMInt64) div Traits^.TypeSize) then begin
   raise EPasLLMGGUF.Create('Tensor "'+aTensor.fName+'" is too large');
  end;
  aTensor.fDataSize:=CountBlocks*Traits^.TypeSize;
 end else begin
  aTensor.fDataSize:=-1;
 end;

end;

procedure TPasLLMGGUF.ReadStreamData(const aPosition,aSize:TPasLLMInt64;const aDestination:Pointer);
var Remaining,ChunkSize:TPasLLMInt64;
    Destination:PPasLLMUInt8;
begin
 if not assigned(fStream) then begin
  raise EPasLLMGGUF.Create('No stream to read tensor data from');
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

procedure TPasLLMGGUF.Clear;
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to length(fTensors)-1 do begin
  FreeAndNil(fTensors[Index]);
 end;
 fTensors:=nil;
 fCount:=0;
 fTensorNames.Clear;
 for Index:=0 to length(fValues)-1 do begin
  FreeAndNil(fValues[Index]);
 end;
 fValues:=nil;
 fKeys.Clear;
 {$if defined(fpc) and defined(unix)}
 if assigned(fMappedFile) then begin
  fpmunmap(fMappedFile,TPasLLMSizeInt(fStreamSize));
  fMappedFile:=nil;
 end;
 {$elseif defined(Windows)}
 if assigned(fMappedFile) then begin
  Windows.UnmapViewOfFile(fMappedFile);
  fMappedFile:=nil;
 end;
 {$ifend}
 if fOwnsStream then begin
  FreeAndNil(fStream);
 end else begin
  fStream:=nil;
 end;
 fOwnsStream:=false;
 fStreamSize:=0;
 fVersion:=0;
 fAlignment:=DefaultAlignment;
 fDataStart:=0;
 fFileName:='';
 fHeaderBuffer:=nil;
 fHeaderBufferStart:=0;
 fHeaderBufferFill:=0;
 fHeaderBufferPosition:=0;
end;

procedure TPasLLMGGUF.LoadFromStream(const aStream:TStream;const aOwnsStream:Boolean);
var Magic:TPasLLMUInt32;
    CountTensors,CountKeys,StartPosition:TPasLLMInt64;
    Index:TPasLLMSizeInt;
    Key:TPasLLMUTF8String;
    ValueType:TPasLLMGGUFValueType;
    Value,AlignmentValue:TPasLLMGGUFValue;
    Tensor:TPasLLMGGUFTensor;
begin

 Clear;

 fStream:=aStream;
 fOwnsStream:=aOwnsStream;

 try

  fStreamSize:=fStream.Size;
  fHeaderBufferStart:=0;
  fHeaderBufferFill:=0;
  fHeaderBufferPosition:=0;

  // Magic and version; version 1 used 32-bit counts and is not supported, a version with only the high half set comes
  // from a big endian file
  if fStreamSize<24 then begin
   raise EPasLLMGGUF.Create('File too small for a GGUF header');
  end;
  Magic:=ReadHeaderUInt32;
  if Magic<>GGUFMagic then begin
   raise EPasLLMGGUF.Create('No GGUF file (wrong magic)');
  end;
  fVersion:=ReadHeaderUInt32;
  if ((fVersion and $ffff)=0) and (fVersion<>0) then begin
   raise EPasLLMGGUF.Create('Big endian GGUF files are not supported');
  end;
  if (fVersion<2) or (fVersion>3) then begin
   raise EPasLLMGGUF.Create('GGUF version '+UIntToStr(fVersion)+' is not supported, only versions 2 and 3');
  end;
  CountTensors:=ReadHeaderUInt64;
  CountKeys:=ReadHeaderUInt64;
  if (CountTensors<0) or (CountTensors>(GetHeaderRemaining div MinimumTensorInfoSize)) or
     (CountKeys<0) or (CountKeys>(GetHeaderRemaining div MinimumKeyValueSize)) then begin
   raise EPasLLMGGUF.Create('Invalid tensor or metadata count in the GGUF header');
  end;

  // Tensor and key indices are signed 32-bit values, and the pointer arrays must fit in this process.
  if (CountTensors>High(TPasLLMInt32)) or (CountKeys>High(TPasLLMInt32)) or
     (CountTensors>(High(TPasLLMSizeInt) div SizeOf(Pointer))) or
     (CountKeys>(High(TPasLLMSizeInt) div SizeOf(Pointer))) then begin
   raise EPasLLMGGUF.Create('GGUF header indices exceed addressable memory');
  end;

  // Metadata key-value pairs
  SetLength(fValues,CountKeys);
  for Index:=0 to CountKeys-1 do begin
   Key:=ReadHeaderString;
   ValueType:=ReadHeaderValueType;
   if fKeys.Add(Key)<0 then begin
    raise EPasLLMGGUF.Create('Duplicate metadata key "'+Key+'"');
   end;
   Value:=TPasLLMGGUFValue.Create;
   fValues[Index]:=Value;
   Value.fName:=Key;
   ReadHeaderValue(Value,ValueType,0);
  end;

  // The alignment of the data section, a power of two
  AlignmentValue:=FindValue('general.alignment');
  if assigned(AlignmentValue) then begin
   if (not TPasLLMGGUFValue.IsIntegerType(AlignmentValue.fValueType)) or
      (AlignmentValue.fValueType=TPasLLMGGUFValueType.Bool) or
      (AlignmentValue.fIntegerValue<=0) or
      (AlignmentValue.fIntegerValue>(TPasLLMInt64(1) shl 30)) or
      ((AlignmentValue.fIntegerValue and (AlignmentValue.fIntegerValue-1))<>0) then begin
    raise EPasLLMGGUF.Create('Invalid general.alignment, it must be a power of two');
   end;
   fAlignment:=AlignmentValue.fIntegerValue;
  end;

  // Tensor infos
  SetLength(fTensors,CountTensors);
  for Index:=0 to CountTensors-1 do begin
   Tensor:=TPasLLMGGUFTensor.Create(self);
   fTensors[Index]:=Tensor;
   ReadHeaderTensorInfo(Tensor);
   if fTensorNames.Add(Tensor.fName)<0 then begin
    raise EPasLLMGGUF.Create('Duplicate tensor name "'+Tensor.fName+'"');
   end;
   inc(fCount);
  end;

  // The data section starts at the next aligned position, every tensor at an aligned offset inside it
  fDataStart:=GetHeaderPosition;
  fDataStart:=((fDataStart+fAlignment)-1) and not (fAlignment-1);
  for Index:=0 to fCount-1 do begin
   Tensor:=fTensors[Index];
   if (Tensor.fDataOffset and (fAlignment-1))<>0 then begin
    raise EPasLLMGGUF.Create('Tensor "'+Tensor.fName+'" has a data offset that is not aligned to '+IntToStr(fAlignment)+' bytes');
   end;
   if Tensor.fDataSize>=0 then begin
    StartPosition:=fDataStart+Tensor.fDataOffset;
    if (StartPosition<fDataStart) or (StartPosition>fStreamSize) or (Tensor.fDataSize>(fStreamSize-StartPosition)) then begin
     raise EPasLLMGGUF.Create('Tensor "'+Tensor.fName+'" has data outside of the file');
    end;
   end;
  end;

  fHeaderBuffer:=nil;

 except
  Clear;
  raise;
 end;

end;

procedure TPasLLMGGUF.LoadFromFile(const aFileName:TPasLLMUTF8String);
{$ifdef Windows}
var Mapping:Windows.THandle;
{$endif}
begin
 LoadFromStream(TFileStream.Create(String(aFileName),fmOpenRead or fmShareDenyWrite),true);
 fFileName:=aFileName;

 // The OS pages packed rows on demand. A stream remains available when mapping is unavailable.
 {$if defined(fpc) and defined(unix)}
 if {$if sizeof(pointer)<8}(fStreamSize<=high(TPasLLMSizeInt)) and {$ifend}(fStreamSize>0) then begin
  fMappedFile:=fpmmap(nil,TPasLLMSizeInt(fStreamSize),PROT_READ,MAP_PRIVATE,TFileStream(fStream).Handle,0);
  if fMappedFile=MAP_FAILED then begin
   fMappedFile:=nil;
  end;
 end;
 {$elseif defined(Windows)}
 if {$if sizeof(pointer)<8}(fStreamSize<=high(TPasLLMSizeInt)) and {$ifend}(fStreamSize>0) then begin
  Mapping:=Windows.CreateFileMapping(TFileStream(fStream).Handle,nil,PAGE_READONLY,0,0,nil);
  if Mapping<>0 then begin
   try
    fMappedFile:=Windows.MapViewOfFile(Mapping,FILE_MAP_READ,0,0,0);
   finally
    Windows.CloseHandle(Mapping);
   end;
  end;
 end;
 {$ifend}
end;

function TPasLLMGGUF.IndexOfKey(const aKey:TPasLLMUTF8String):TPasLLMInt32;
begin
 result:=fKeys.IndexOf(aKey);
end;

function TPasLLMGGUF.HasKey(const aKey:TPasLLMUTF8String):Boolean;
begin
 result:=fKeys.IndexOf(aKey)>=0;
end;

function TPasLLMGGUF.FindValue(const aKey:TPasLLMUTF8String):TPasLLMGGUFValue;
var Index:TPasLLMInt32;
begin
 Index:=fKeys.IndexOf(aKey);
 if Index>=0 then begin
  result:=fValues[Index];
 end else begin
  result:=nil;
 end;
end;

function TPasLLMGGUF.GetString(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMUTF8String):TPasLLMUTF8String;
var Value:TPasLLMGGUFValue;
begin
 Value:=FindValue(aKey);
 if assigned(Value) then begin
  result:=Value.AsString;
 end else begin
  result:=aDefault;
 end;
end;

function TPasLLMGGUF.GetInteger(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMInt64):TPasLLMInt64;
var Value:TPasLLMGGUFValue;
begin
 Value:=FindValue(aKey);
 if assigned(Value) then begin
  result:=Value.AsInteger;
 end else begin
  result:=aDefault;
 end;
end;

function TPasLLMGGUF.GetFloat(const aKey:TPasLLMUTF8String;const aDefault:TPasLLMDouble):TPasLLMDouble;
var Value:TPasLLMGGUFValue;
begin
 Value:=FindValue(aKey);
 if assigned(Value) then begin
  result:=Value.AsFloat;
 end else begin
  result:=aDefault;
 end;
end;

function TPasLLMGGUF.GetBoolean(const aKey:TPasLLMUTF8String;const aDefault:Boolean):Boolean;
var Value:TPasLLMGGUFValue;
begin
 Value:=FindValue(aKey);
 if assigned(Value) then begin
  result:=Value.AsBoolean;
 end else begin
  result:=aDefault;
 end;
end;

function TPasLLMGGUF.GetStringArray(const aKey:TPasLLMUTF8String):TPasLLMUTF8StringDynamicArray;
var Value:TPasLLMGGUFValue;
begin
 Value:=FindValue(aKey);
 if assigned(Value) then begin
  result:=Value.AsStringArray;
 end else begin
  result:=nil;
 end;
end;

function TPasLLMGGUF.GetIntegerArray(const aKey:TPasLLMUTF8String):TPasLLMGGUFInt64DynamicArray;
var Value:TPasLLMGGUFValue;
begin
 Value:=FindValue(aKey);
 if assigned(Value) then begin
  result:=Value.AsIntegerArray;
 end else begin
  result:=nil;
 end;
end;

function TPasLLMGGUF.GetFloatArray(const aKey:TPasLLMUTF8String):TPasLLMGGUFDoubleDynamicArray;
var Value:TPasLLMGGUFValue;
begin
 Value:=FindValue(aKey);
 if assigned(Value) then begin
  result:=Value.AsFloatArray;
 end else begin
  result:=nil;
 end;
end;

function TPasLLMGGUF.IndexOf(const aName:TPasLLMUTF8String):TPasLLMInt32;
begin
 result:=fTensorNames.IndexOf(aName);
end;

function TPasLLMGGUF.Find(const aName:TPasLLMUTF8String):TPasLLMGGUFTensor;
var Index:TPasLLMInt32;
begin
 Index:=fTensorNames.IndexOf(aName);
 if Index>=0 then begin
  result:=fTensors[Index];
 end else begin
  result:=nil;
 end;
end;

procedure TPasLLMGGUF.ReadTensorData(const aIndex:TPasLLMInt32;const aDestination:Pointer);
begin
 GetCheckedTensor(aIndex).ReadData(aDestination);
end;

function TPasLLMGGUF.ReadTensorAsFloats(const aIndex:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 result:=GetCheckedTensor(aIndex).ReadAsFloats;
end;

initialization
 InitializeFP4Scales;
end.
