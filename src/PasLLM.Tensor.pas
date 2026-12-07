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
unit PasLLM.Tensor;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     Math,
     PasMP,
     PasLLM.Types;

type TPasLLMBaseDataType=
      (
       F32,
       F16,
       BF16,
       F8_E5M2,
       F8_E4M3,
       I64,
       I32,
       I16,
       I8,
       U8
      );

     TPasLLMTensorDataType=
      (
       Unknown,
       I8,
       U8,
       Q3F8,
       Q6F16,
       Q7F8,
       Q40,
       Q40NL,
       Q41NL,
       Q42NL,
       Q43NL,
       Q80,
       F8_E4M3,
       F8_E5M2,
       BF16,
       F16,
       F32,
       I32
      );

     { TPasLLMDataTypeData }
     TPasLLMDataTypeData=record
      Name:TPasLLMUTF8String; // Name of the data type
      Size:TPasLLMSizeInt; // Size in bytes of the data type
      Bits:TPasLLMSizeInt; // Number of bits of the data type
      GroupSize:TPasLLMSizeInt; // Number of bits of the data type
      GroupBytes:TPasLLMSizeInt; // Number of bits of the data type
     end;
     PPasLLMDataTypeData=^TPasLLMDataTypeData;

     { TPasLLMTensor }
     TPasLLMTensor=class
      private
       fDataType:TPasLLMTensorDataType;
       fAllocated:Boolean; // True if the quantized tensor was allocated or memory mapped
       fDataSize:TPasLLMSizeInt;
       fSize:TPasLLMSizeInt; // Size in items (not bytes) of the quantized tensor
       fValues:Pointer; // Quantized or non-quantized values
      public
       constructor Create(const aDim:TPasLLMInt32;const aDataType:TPasLLMTensorDataType); reintroduce; overload; // Create a quantized tensor with the given dimension
       constructor Create(const aQ:PPasLLMInt8Array;const aSize:TPasLLMSizeInt;const aDataType:TPasLLMTensorDataType); reintroduce; overload; // Create a quantized tensor with the given quantized values and scaling factors
       constructor Create(const aRawPointer:Pointer;const aDataType:TPasLLMTensorDataType;const aDimensions:array of TPasLLMSizeInt); reintroduce; overload; // Create a quantized tensor
       destructor Destroy; override;
       procedure Reset;
       procedure Dequantize(const aX:PPasLLMFloatArray;const aCount:TPasLLMSizeInt); // Dequantize the given quantized tensor into the given float array
       procedure Quantize(const aX:PPasLLMFloatArray;const aCount:TPasLLMSizeInt); // Quantize the given float array into the quantized tensor
      public
       property DataType:TPasLLMTensorDataType read fDataType;
       property Size:TPasLLMSizeInt read fSize; // Size in items (not bytes) of the quantized tensor
       property Values:Pointer read fValues; // Quantized values
     end;

     TPasLLMTensors=array of TPasLLMTensor;

     TPasLLMExpertTensors=array of TPasLLMTensors;

     TPasLLMAttentionType=(None,Full,SlidingWindow);
     TPasLLMAttentionTypes=array of TPasLLMAttentionType;

     TPasLLMSWAType=(None,Standard,Chunked,Symmetric);

const PasLLMBaseDataTypes:array[TPasLLMBaseDataType] of TPasLLMDataTypeData=
       (
        (Name:'F32';Size:4;Bits:32;GroupSize:1;GroupBytes:4), // 32-bit float
        (Name:'F16';Size:2;Bits:16;GroupSize:1;GroupBytes:2), // 16-bit float
        (Name:'BF16';Size:2;Bits:16;GroupSize:1;GroupBytes:2), // 16-bit bfloat
        (Name:'F8_E5M2';Size:1;Bits:8;GroupSize:1;GroupBytes:1), // 8-bit float E5M2
        (Name:'F8_E4M3';Size:1;Bits:8;GroupSize:1;GroupBytes:1), // 8-bit float E4M3
        (Name:'I64';Size:8;Bits:64;GroupSize:1;GroupBytes:8), // 64-bit signed integer
        (Name:'I32';Size:4;Bits:32;GroupSize:1;GroupBytes:4), // 32-bit signed integer
        (Name:'I16';Size:2;Bits:16;GroupSize:1;GroupBytes:2), // 16-bit signed integer
        (Name:'I8';Size:1;Bits:8;GroupSize:1;GroupBytes:1), // 8-bit signed integer
        (Name:'U8';Size:1;Bits:8;GroupSize:1;GroupBytes:1) // 8-bit unsigned integer
       );

      PasLLMTensorDataTypes:array[TPasLLMTensorDataType] of TPasLLMDataTypeData=
       (
        (Name:'Unknown';Size:0;Bits:0;GroupSize:0;GroupBytes:0),
        (Name:'I8';Size:1;Bits:8;GroupSize:1;GroupBytes:1), // 8-bit signed integer
        (Name:'U8';Size:1;Bits:8;GroupSize:1;GroupBytes:1), // 8-bit unsigned integer
        (Name:'Q3F8';Size:0;Bits:4;GroupSize:8;GroupBytes:4), // 3-bit 8x values with fp8e5m2 scale
        (Name:'Q6F16';Size:1;Bits:8;GroupSize:8;GroupBytes:8), // 6-bit 8x values with fp16 scale
        (Name:'Q7F8';Size:1;Bits:8;GroupSize:8;GroupBytes:8), // 7-bit 8x values with fp8e5m2 scale
        (Name:'Q40';Size:0;Bits:4;GroupSize:32;GroupBytes:18), // 4-bit quantized float
        (Name:'Q40NL';Size:0;Bits:4;GroupSize:32;GroupBytes:18), // 4-bit quantized float (non-linear)
        (Name:'Q41NL';Size:0;Bits:4;GroupSize:32;GroupBytes:18), // 4-bit quantized float (non-linear)
        (Name:'Q42NL';Size:0;Bits:4;GroupSize:32;GroupBytes:18), // 4-bit quantized float (non-linear)
        (Name:'Q43NL';Size:0;Bits:4;GroupSize:32;GroupBytes:19), // 4-bit quantized float (non-linear)
        (Name:'Q80';Size:1;Bits:8;GroupSize:32;GroupBytes:34), // 8-bit quantized float
        (Name:'F8_E4M3';Size:1;Bits:8;GroupSize:1;GroupBytes:1), // 8-bit float E4M3
        (Name:'F8_E5M2';Size:1;Bits:8;GroupSize:1;GroupBytes:1), // 8-bit float E5M2
        (Name:'BF16';Size:2;Bits:16;GroupSize:1;GroupBytes:2), // 16-bit bfloat
        (Name:'F16';Size:2;Bits:16;GroupSize:1;GroupBytes:2), // 16-bit float
        (Name:'F32';Size:4;Bits:32;GroupSize:1;GroupBytes:4), // 32-bit float
        (Name:'I32';Size:4;Bits:32;GroupSize:1;GroupBytes:4) // 32-bit signed integer, for token ids
       );

{$if defined(cpu386) or defined(cpuamd64) or defined(cpux86_64) or defined(cpux64)}
const PasLLMCPUFeatures_X86_F16C_Mask=1 shl 0;
      PasLLMCPUFeatures_X86_SSE42_Mask=1 shl 1;
      PasLLMCPUFeatures_X86_PCLMUL_Mask=1 shl 2;
      PasLLMCPUFeatures_X86_AVX_Mask=1 shl 3;
      PasLLMCPUFeatures_X86_AVX2_Mask=1 shl 4;
      PasLLMCPUFeatures_X86_FMA3_Mask=1 shl 5;

type TPasLLMCPUFeatures=TPasLLMUInt32;

var PasLLMCPUFeatures:TPasLLMCPUFeatures=0;
{$ifend}

var FloatToHalfFloatBaseTable:array[0..511] of TPasLLMUInt16;
    FloatToHalfFloatShiftTable:array[0..511] of TPasLLMUInt8;

    HalfFloatToFloatMantissaTable:array[0..2047] of TPasLLMUInt32;
    HalfFloatToFloatExponentTable:array[0..63] of TPasLLMUInt32;
    HalfFloatToFloatOffsetTable:array[0..63] of TPasLLMUInt32;

    // Tables for 8-bit floating point formats, just simple lookup tables, since 8-bit are just 256 values
    FP8E5M2ToFloat32Table:array[0..255] of TPasLLMFloat; // Table for converting FP8 E5M2 and E4M3 to float32
    FP8E4M3ToFloat32Table:array[0..255] of TPasLLMFloat; // Table for converting FP8 E5M2 and E4M3 to float32

    // Tables for multiplying FP8 E5M2 and E4M3 with Q80 values, used for quantized matrix multiplication
    FP8E5M2FP8E5M2MulTable:array[0..255,0..255] of TPasLLMFloat; // Table for multiplying FP8 E5M2 values
    FP8E5M2Q80MulTable:array[0..255,0..255] of TPasLLMFloat; // Table for multiplying FP8 E5M2 with Q80 values
    FP8E4M3Q80MulTable:array[0..255,0..255] of TPasLLMFloat; // Table for multiplying FP8 E4M3 with Q80 values

const Q40NLLookUpTable:array[0..15] of TPasLLMInt8=(-127,-127,-101,-78,-57,-39,-23,-10,0,10,23,39,57,78,101,127);
      Q40NLInverseScale=1.0/127.0;

      Q41NLLookUpTable:array[0..15] of TPasLLMInt8=(-127,-127,-93,-65,-41,-23,-10,-3,0,3,10,23,41,65,93,127);
      Q41NLInverseScale=1.0/127.0;

function ConvertBFloat16ToFloat32(const aValue:TPasLLMUInt16):TPasLLMFloat; inline;
function ConvertFloat32ToBFloat16(const aValue:TPasLLMFloat):TPasLLMUInt16; inline;

function ConvertFloat16ToFloat32(const aValue:TPasLLMUInt16):TPasLLMFloat; inline;
function ConvertFloat32ToFloat16(const aValue:TPasLLMFloat):TPasLLMUInt16; inline;
function Float32ToHalfNearestEven(const aValue:TPasLLMFloat):TPasLLMUInt16;

function ConvertFP8E5M2ToFloat32(const aValue:TPasLLMUInt8):TPasLLMFloat;
function ConvertFloat32ToFP8E5M2(const aValue:TPasLLMFloat):TPasLLMUInt8;

function ConvertFP8E4M3ToFloat32(const aValue:TPasLLMUInt8):TPasLLMFloat;
function ConvertFloat32ToFP8E4M3(const aValue:TPasLLMFloat):TPasLLMUInt8;

function ConvertQ3F8ToFloat32(const aValue,aIndex:TPasLLMUInt32):TPasLLMFloat;
function ConvertFloat32ToQ3F8(const aValue0:TPasLLMFloat=0.0;
                              const aValue1:TPasLLMFloat=0.0;
                              const aValue2:TPasLLMFloat=0.0;
                              const aValue3:TPasLLMFloat=0.0;
                              const aValue4:TPasLLMFloat=0.0;
                              const aValue5:TPasLLMFloat=0.0;
                              const aValue6:TPasLLMFloat=0.0;
                              const aValue7:TPasLLMFloat=0.0):TPasLLMUInt32;

function ConvertQ6F16ToFloat32(const aValue:TPasLLMUInt64;const aIndex:TPasLLMUInt32):TPasLLMFloat;
function ConvertFloat32ToQ6F16(const aValue0:TPasLLMFloat=0.0;
                               const aValue1:TPasLLMFloat=0.0;
                               const aValue2:TPasLLMFloat=0.0;
                               const aValue3:TPasLLMFloat=0.0;
                               const aValue4:TPasLLMFloat=0.0;
                               const aValue5:TPasLLMFloat=0.0;
                               const aValue6:TPasLLMFloat=0.0;
                               const aValue7:TPasLLMFloat=0.0):TPasLLMUInt64;

function ConvertQ7F8ToFloat32(const aValue:TPasLLMUInt64;const aIndex:TPasLLMUInt32):TPasLLMFloat;
function ConvertFloat32ToQ7F8(const aValue0:TPasLLMFloat=0.0;
                              const aValue1:TPasLLMFloat=0.0;
                              const aValue2:TPasLLMFloat=0.0;
                              const aValue3:TPasLLMFloat=0.0;
                              const aValue4:TPasLLMFloat=0.0;
                              const aValue5:TPasLLMFloat=0.0;
                              const aValue6:TPasLLMFloat=0.0;
                              const aValue7:TPasLLMFloat=0.0):TPasLLMUInt64;

function DecodeQ40NLValue(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function DecodeQ40NLValueNibble(const aValue:TPasLLMInt32):TPasLLMFloat; inline;
function EncodeQ40NLValue(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function EncodeQ40NLValueNibble(const aValue:TPasLLMFloat):TPasLLMInt32; inline;

function DecodeQ41NLValue(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function DecodeQ41NLValueNibble(const aValue:TPasLLMInt32):TPasLLMFloat; inline;
function EncodeQ41NLValue(const aValue:TPasLLMFloat):TPasLLMFloat; inline;
function EncodeQ41NLValueNibble(const aValue:TPasLLMFloat):TPasLLMInt32; inline;

function DecodeQ42NLValue(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMFloat; inline;
function DecodeQ42NLValueNibble(const aValue:TPasLLMInt32;const aCurve:TPasLLMFloat):TPasLLMFloat; inline;
function EncodeQ42NLValue(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMFloat;
function EncodeQ42NLValueNibble(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMInt32;

function DecodeQ43NLValue(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMFloat; inline;
function DecodeQ43NLValueNibble(const aValue:TPasLLMInt32;const aCurve:TPasLLMFloat):TPasLLMFloat; inline;
function EncodeQ43NLValue(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMFloat;
function EncodeQ43NLValueNibble(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMInt32;

// Detects the instruction set extensions of the CPU, once
procedure CheckCPU;

// Q80 quantization in plain Pascal, the reference of the assembler variants
procedure PascalQuantizeQ80(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
procedure PascalQuantizeF8E5M2(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);

implementation

uses PasLLM.Backend.CPU.AArch64;

// Generate the lookup tables for half-float conversion in both directions
procedure GenerateHalfFloatLookUpTables;
var i,e:TPasLLMInt32;
    Mantissa,Exponent:TPasLLMUInt32;
begin
 for i:=0 to 255 do begin
  e:=i-127;
  case e of
   -127..-25:begin
    // Very small numbers maps to zero
    FloatToHalfFloatBaseTable[i or $000]:=$0000;
    FloatToHalfFloatBaseTable[i or $100]:=$8000;
    FloatToHalfFloatShiftTable[i or $000]:=24;
    FloatToHalfFloatShiftTable[i or $100]:=24;
   end;
   -24..-15:begin
    // Small numbers maps to denormals
    FloatToHalfFloatBaseTable[i or $000]:=($0400 shr ((-e)-14)) or $0000;
    FloatToHalfFloatBaseTable[i or $100]:=($0400 shr ((-e)-14)) or $8000;
    FloatToHalfFloatShiftTable[i or $000]:=(-e)-1;
    FloatToHalfFloatShiftTable[i or $100]:=(-e)-1;
   end;
   -14..15:begin
    // Normal numbers just loses precision
    FloatToHalfFloatBaseTable[i or $000]:=((e+15) shl 10) or $0000;
    FloatToHalfFloatBaseTable[i or $100]:=((e+15) shl 10) or $8000;
    FloatToHalfFloatShiftTable[i or $000]:=13;
    FloatToHalfFloatShiftTable[i or $100]:=13;
   end;
   16..127:begin
    // Large numbers maps to infinity
    FloatToHalfFloatBaseTable[i or $000]:=$7c00;
    FloatToHalfFloatBaseTable[i or $100]:=$fc00;
    FloatToHalfFloatShiftTable[i or $000]:=24;
    FloatToHalfFloatShiftTable[i or $100]:=24;
   end;
   else begin
    // Infinity and NaN's stay infinity and NaN's
    FloatToHalfFloatBaseTable[i or $000]:=$7c00;
    FloatToHalfFloatBaseTable[i or $100]:=$fc00;
    FloatToHalfFloatShiftTable[i or $000]:=13;
    FloatToHalfFloatShiftTable[i or $100]:=13;
   end;
  end;
 end;
 begin
  begin
   HalfFloatToFloatMantissaTable[0]:=0;
   for i:=1 to 1023 do begin
    Mantissa:=i shl 13;
    Exponent:=0;
    while (Mantissa and $00800000)=0 do begin // While not normalized
     dec(Exponent,$00800000);                 // Decrement exponent by 1 shl 23
     Mantissa:=Mantissa shl 1;                // Shift mantissa
    end;
    Mantissa:=Mantissa and not $00800000;     // Clear leading 1 bit
    inc(Exponent,$38800000);                  // Adjust bias by (127-14) shl 23
    HalfFloatToFloatMantissaTable[i]:=Mantissa or Exponent;
   end;
   for i:=1024 to 2047 do begin
    HalfFloatToFloatMantissaTable[i]:=TPasLLMUInt32($38000000)+TPasLLMUInt32(TPasLLMUInt32(i-1024) shl 13);
   end;
  end;
  begin
   HalfFloatToFloatExponentTable[0]:=0;
   for i:=1 to 30 do begin
    HalfFloatToFloatExponentTable[i]:=i shl 23;
   end;
   HalfFloatToFloatExponentTable[31]:=$47800000;
   HalfFloatToFloatExponentTable[32]:=TPasLLMUInt32($80000000);
   for i:=33 to 62 do begin
    HalfFloatToFloatExponentTable[i]:=TPasLLMUInt32(TPasLLMUInt32(i-32) shl 23) or TPasLLMUInt32($80000000);
   end;
   HalfFloatToFloatExponentTable[63]:=$c7800000;
  end;
  begin
   HalfFloatToFloatOffsetTable[0]:=0;
   for i:=1 to 31 do begin
    HalfFloatToFloatOffsetTable[i]:=1024;
   end;
   HalfFloatToFloatOffsetTable[32]:=0;
   for i:=33 to 63 do begin
    HalfFloatToFloatOffsetTable[i]:=1024;
   end;
  end;
 end;
end;

// BFloat16 to Float32 conversion, bfloat16 is just a truncated float32, so we can just convert it by shifting the bits
function ConvertBFloat16ToFloat32(const aValue:TPasLLMUInt16):TPasLLMFloat;
var Casted:TPasLLMUInt32;
begin
 Casted:=TPasLLMUInt32(aValue) shl 16;
 result:=TPasLLMFloat(Pointer(@Casted)^);
end;

// Float32 to BFloat16 conversion, bfloat16 is just a truncated float32, so we can just convert it by shifting the bits
function ConvertFloat32ToBFloat16(const aValue:TPasLLMFloat):TPasLLMUInt16;
var CastedValue:TPasLLMUInt32 absolute aValue;
begin
 result:=TPasLLMUInt16(CastedValue shr 16);
end;

// Float16 to Float32 conversion, float16 is a half-precision floating point format, we need to convert it to float32
// This is done by looking up the base and shift values for the exponent and mantissa
// and combining them to form the float32 representation
function ConvertFloat16ToFloat32(const aValue:TPasLLMUInt16):TPasLLMFloat;
var f:TPasLLMUInt32;
begin
 f:=HalfFloatToFloatMantissaTable[HalfFloatToFloatOffsetTable[aValue shr 10]+(aValue and $3ff)]+
    HalfFloatToFloatExponentTable[aValue shr 10];
 result:=TPasLLMFloat(pointer(@f)^);
end;

// Float32 to Float16 conversion, float16 is a half-precision floating point format, we need to convert it from float32
// This is done by looking up the base and shift values for the exponent and mantissa
// and combining them to form the float16 representation
function ConvertFloat32ToFloat16(const aValue:TPasLLMFloat):TPasLLMUInt16;
var CastedValue:TPasLLMUInt32 absolute aValue;
begin
 result:=FloatToHalfFloatBaseTable[CastedValue shr 23]+TPasLLMUInt16((CastedValue and $007fffff) shr FloatToHalfFloatShiftTable[CastedValue shr 23]);
end;

function Float32ToHalfNearestEven(const aValue:TPasLLMFloat):TPasLLMUInt16;
var Bits,Sign,Mantissa,Remainder,Halfway,Value:TPasLLMUInt32;
    Exponent,Shift:TPasLLMInt32;
begin
 Bits:=PPasLLMUInt32(Pointer(@aValue))^;
 Sign:=(Bits shr 16) and $8000;
 Exponent:=TPasLLMInt32((Bits shr 23) and $ff)-127;
 Mantissa:=Bits and $7fffff;

 // Round normal and subnormal significands separately and preserve infinities and NaNs.
 if Exponent=128 then begin
  // Infinity or NaN
  if Mantissa<>0 then begin
   Value:=Sign or $7e00;
  end else begin
   Value:=Sign or $7c00;
  end;
 end else if Exponent>15 then begin
  // Too large for half precision
  Value:=Sign or $7c00;
 end else if Exponent>=-14 then begin
  // Normal half, a carry out of the mantissa moves on into the exponent as it should
  Value:=(Sign or (TPasLLMUInt32(Exponent+15) shl 10)) or (Mantissa shr 13);
  Remainder:=Mantissa and $1fff;
  if (Remainder>$1000) or ((Remainder=$1000) and ((Value and 1)<>0)) then begin
   inc(Value);
  end;
 end else if Exponent>=-25 then begin
  // Subnormal half in units of 2^-24
  Mantissa:=Mantissa or $800000;
  Shift:=-(Exponent+1);
  Value:=Mantissa shr Shift;
  Remainder:=Mantissa and ((TPasLLMUInt32(1) shl Shift)-1);
  Halfway:=TPasLLMUInt32(1) shl (Shift-1);
  if (Remainder>Halfway) or ((Remainder=Halfway) and ((Value and 1)<>0)) then begin
   inc(Value);
  end;
  Value:=Sign or Value;
 end else begin
  Value:=Sign;
 end;
 result:=TPasLLMUInt16(Value);
end;

// Convert FP8E5M2 to Float32
function ConvertFP8E5M2ToFloat32(const aValue:TPasLLMUInt8):TPasLLMFloat;
var Sign,Exponent,Mantissa,Casted,Shift:TPasLLMUInt32;
begin
 Sign:=TPasLLMUInt32(aValue) and $80;
 Exponent:=(TPasLLMUInt32(aValue) shr 2) and $1f;
 Mantissa:=TPasLLMUInt32(aValue) and $03;
 if Exponent=$1f then begin
  if Mantissa<>0 then begin
   // NaN
   Casted:=TPasLLMUInt32($7fc00000) or TPasLLMUInt32(Sign shl 24);
  end else begin
   // Infinity
   Casted:=TPasLLMUInt32($7f800000) or TPasLLMUInt32(Sign shl 24);
  end;
 end else if Exponent=0 then begin
  if Mantissa=0 then begin
   // Zero
   Casted:=TPasLLMUInt32(Sign shl 24);
  end else begin
   // Denormalized number
   Shift:=3-((TPasMPMath.BitScanReverse(Mantissa)+1) and 3);
   Casted:=TPasLLMUInt32(((113-Shift)) shl 23) or (TPasLLMUInt32((Mantissa shl Shift) and 3) shl 21) or TPasLLMUInt32(Sign shl 24);
  end;
 end else begin
  // Normalized number
  Casted:=TPasLLMUInt32((Exponent+112) shl 23)+TPasLLMUInt32(Mantissa shl 21)+TPasLLMUInt32(Sign shl 24);
 end;
 result:=TPasLLMFloat(pointer(@Casted)^);
end;

// Convert Float32 to FP8E5M2
function ConvertFloat32ToFP8E5M2(const aValue:TPasLLMFloat):TPasLLMUInt8;
var CastedValue:TPasLLMUInt32 absolute aValue;
    Sign,Mantissa,Offset:TPasLLMUInt32;
    Exponent:TPasLLMInt32;
    IsDenormal,RoundUp:Boolean;
begin
 Sign:=(CastedValue shr 24) and $80;
 result:=Sign;
 if IsNaN(aValue) then begin
  // NaN
  result:=result or $7e;
 end else if abs(aValue)>=61440.0 then begin
  // Infinity
  result:=result or $7c;
 end else begin
  Exponent:=((CastedValue shr 23) and $ff)-112; // Get the exponent and adjust it
  if (CastedValue=0) or (Exponent<-2) then begin
   // Zero or underflow
   // Do nothing, result is already 0 with sign bit
  end else begin
   Mantissa:=CastedValue and $007fffff;
   IsDenormal:=Exponent<=0;
   RoundUp:=false;
   if IsDenormal then begin
    Offset:=1-Exponent;
    RoundUp:=(Mantissa and ((1 shl Offset)-1))<>0;
    Mantissa:=(Mantissa or $800000) shr Offset;
   end;
   RoundUp:=RoundUp or ((Mantissa and $2fffff)<>0);
   if ((Mantissa and $100000)<>0) and RoundUp then begin
    inc(Mantissa,$200000);
    if (Mantissa and $800000)<>0 then begin
     Mantissa:=0;
     inc(Exponent);
    end;
   end;
   if not IsDenormal then begin
    result:=result or (Exponent shl 2);
   end;
   result:=result or (Mantissa shr 21);
  end;
 end;
end;

// Convert FP8E4M3 to Float32
function ConvertFP8E4M3ToFloat32(const aValue:TPasLLMUInt8):TPasLLMFloat;
var Sign,Exponent,Mantissa,Casted,Shift:TPasLLMUInt32;
begin
 Sign:=TPasLLMUInt32(aValue) and $80;
 Exponent:=(TPasLLMUInt32(aValue) shr 3) and $0f;
 Mantissa:=TPasLLMUInt32(aValue) and $07;
 if (Exponent=$0f) and (Mantissa=$7) then begin
   // NaN
   Casted:=TPasLLMUInt32($7fc00000) or TPasLLMUInt32(Sign shl 24);
 end else if Exponent=0 then begin
  if Mantissa=0 then begin
   Casted:=TPasLLMUInt32(Sign shl 24); // Zero
  end else begin
   // Denormalized number
   Shift:=4-(TPasMPMath.BitScanReverse(Mantissa)+1);
   Casted:=TPasLLMUInt32(((121-Shift)) shl 23) or (TPasLLMUInt32((Mantissa shl Shift) and 7) shl 20) or TPasLLMUInt32(Sign shl 24);
  end;
 end else begin
  // Normalized number
  Casted:=TPasLLMUInt32((Exponent+120) shl 23) or (TPasLLMUInt32(Mantissa shl 20)) or TPasLLMUInt32(Sign shl 24);
 end;
 result:=TPasLLMFloat(pointer(@Casted)^);
end;

// Convert Float32 to FP8E4M3
function ConvertFloat32ToFP8E4M3(const aValue:TPasLLMFloat):TPasLLMUInt8;
var CastedValue:TPasLLMUInt32 absolute aValue;
    Sign,Mantissa,Offset:TPasLLMUInt32;
    Exponent:TPasLLMInt32;
    IsDenormal,RoundUp:Boolean;
begin
 Sign:=(CastedValue shr 24) and $80;
 if IsNaN(aValue) or (abs(aValue)>464.0) then begin
  result:=Sign or $7f; // NaN. FP8E4M3 does not support infinity
 end else begin
  Exponent:=((CastedValue shr 23) and $ff)-120; // Get the exponent and adjust it
  Mantissa:=CastedValue and $007fffff;
  result:=Sign;
  if Exponent<-3 then begin
   // Underflow, return zero
   // Do nothing, result is already 0 with sign bit
  end else begin
   IsDenormal:=Exponent<=0;
   RoundUp:=false;
   if IsDenormal then begin
    Offset:=1-Exponent;
    RoundUp:=(Mantissa and ((1 shl Offset)-1))<>0;
    Mantissa:=(Mantissa or $800000) shr Offset;
   end;
   RoundUp:=RoundUp or ((Mantissa and $17ffff)<>0);
   if ((Mantissa and $080000)<>0) and RoundUp then begin
    inc(Mantissa,$100000);
    if (Mantissa and $800000)<>0 then begin
     Mantissa:=0;
     inc(Exponent);
    end;
   end;
   if not IsDenormal then begin
    result:=result or (Exponent shl 3);
   end;
   result:=result or (Mantissa shr 20);
  end;
 end;
end;

// Convert Q3F8 to Float32
// Q3F8 is a quantized format, where 8 values are quantized into 32 bits, 3-bit normalized signed integer per value plus one shared fp8e5m2 scale factor
function ConvertQ3F8ToFloat32(const aValue,aIndex:TPasLLMUInt32):TPasLLMFloat;
begin
 result:=(TPasLLMInt32(TPasLLMUInt32(TPasLLMUInt32(aValue shr (8+((aIndex and 7)*3))) and $07))-4)* // Get the 3-bit value
         (FP8E5M2ToFloat32Table[aValue and $ff]*-0.25); // Scale it by the shared fp8e5m2 scale factor and by -0.25 (2 bits of precision excluding flipped sign bit)
//       (ConvertFP8E5M2ToFloat32(aValue and $ff)*-0.25); // Scale it by the shared fp8e5m2 scale factor and by -0.25 (2 bits of precision excluding flipped sign bit)
end;

// Convert Float32 to Q3F8
// Q3F8 is a quantized format, where 8 values are quantized into 32 bits, 3-bit normalized signed integer per value plus one shared fp8e5m2 scale factor
function ConvertFloat32ToQ3F8(const aValue0:TPasLLMFloat;
                             const aValue1:TPasLLMFloat;
                             const aValue2:TPasLLMFloat;
                             const aValue3:TPasLLMFloat;
                             const aValue4:TPasLLMFloat;
                             const aValue5:TPasLLMFloat;
                             const aValue6:TPasLLMFloat;
                             const aValue7:TPasLLMFloat):TPasLLMUInt32;
var MaxValue,Value,Value0,Value1,Value2,Value3,Value4,Value5,Value6,Value7:TPasLLMFloat;
begin

 // Find the maximum absolute value among the 8 values
 MaxValue:=abs(aValue0);
 Value:=abs(aValue1);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue2);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue3);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue4);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue5);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue6);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue7);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;

 // Ensuring that the maximum value has the right rounded quantization range by converting it to FP8E5M2 and back to Float32
 MaxValue:=FP8E5M2ToFloat32Table[ConvertFloat32ToFP8E5M2(MaxValue) and $ff];

 // If the maximum value is zero, we return zero in order to avoid division by zero
 if IsZero(MaxValue) then begin

  // Return zero
  result:=0;

 end else begin

  // Otherwise:

  // Normalize the values by the maximum value
  Value0:=aValue0/MaxValue;
  Value1:=aValue1/MaxValue;
  Value2:=aValue2/MaxValue;
  Value3:=aValue3/MaxValue;
  Value4:=aValue4/MaxValue;
  Value5:=aValue5/MaxValue;
  Value6:=aValue6/MaxValue;
  Value7:=aValue7/MaxValue;

  // Encode the Q3F8 32-bit value
  result:=(TPasLLMUInt32(ConvertFloat32ToFP8E5M2(MaxValue)) and $ff) or // Store the scale factor in the lowest byte as fp8e5m2
          ((TPasLLMUInt32(round(Min(Max(4.0-(Value0*4.0),0.0),7.0)) and $07) shl 8) or // Store the values as a 3-bit signed integers, quantized to the range -4 to 3
           (TPasLLMUInt32(round(Min(Max(4.0-(Value1*4.0),0.0),7.0)) and $07) shl 11) or
           (TPasLLMUInt32(round(Min(Max(4.0-(Value2*4.0),0.0),7.0)) and $07) shl 14) or
           (TPasLLMUInt32(round(Min(Max(4.0-(Value3*4.0),0.0),7.0)) and $07) shl 17) or
           (TPasLLMUInt32(round(Min(Max(4.0-(Value4*4.0),0.0),7.0)) and $07) shl 20) or
           (TPasLLMUInt32(round(Min(Max(4.0-(Value5*4.0),0.0),7.0)) and $07) shl 23) or
           (TPasLLMUInt32(round(Min(Max(4.0-(Value6*4.0),0.0),7.0)) and $07) shl 26) or
           (TPasLLMUInt32(round(Min(Max(4.0-(Value7*4.0),0.0),7.0)) and $07) shl 29));

  // Done

 end;

end;

// Convert Q6F16 to Float32
// Q6F16 is a quantized format, where 8 values are quantized into 64 bits, 6-bit normalized signed integer per value plus one shared fp16 scale factor
function ConvertQ6F16ToFloat32(const aValue:TPasLLMUInt64;const aIndex:TPasLLMUInt32):TPasLLMFloat;
begin
 result:=(TPasLLMInt64(TPasLLMUInt64(TPasLLMUInt64(aValue shr (16+((aIndex and 7)*6))) and $3f))-32)* // Get the 6-bit value
         (ConvertFloat16ToFloat32(aValue and $ffff)*-0.03125); // Scale it by the shared fp16 scale factor and by -0.03125 (5 bits of precision excluding flipped sign bit)
end;

// Convert Float32 to Q6F16
// Q6F16 is a quantized format, where 8 values are quantized into 64 bits, 6-bit normalized signed integer per value plus one shared fp16 scale factor
function ConvertFloat32ToQ6F16(const aValue0:TPasLLMFloat;
                               const aValue1:TPasLLMFloat;
                               const aValue2:TPasLLMFloat;
                               const aValue3:TPasLLMFloat;
                               const aValue4:TPasLLMFloat;
                               const aValue5:TPasLLMFloat;
                               const aValue6:TPasLLMFloat;
                               const aValue7:TPasLLMFloat):TPasLLMUInt64;
var MaxValue,Value,Value0,Value1,Value2,Value3,Value4,Value5,Value6,Value7:TPasLLMFloat;
begin

 // Find the maximum absolute value among the 8 values
 MaxValue:=abs(aValue0);
 Value:=abs(aValue1);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue2);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue3);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue4);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue5);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue6);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue7);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;

 // Ensuring that the maximum value has the right rounded quantization range by converting it to FP8E5M2 and back to Float32
 MaxValue:=ConvertFloat16ToFloat32(ConvertFloat32ToFloat16(MaxValue));

 // If the maximum value is zero, we return zero in order to avoid division by zero
 if IsZero(MaxValue) then begin

  // Return zero
  result:=0;

 end else begin

  // Otherwise:

  // Normalize the values by the maximum value
  Value0:=aValue0/MaxValue;
  Value1:=aValue1/MaxValue;
  Value2:=aValue2/MaxValue;
  Value3:=aValue3/MaxValue;
  Value4:=aValue4/MaxValue;
  Value5:=aValue5/MaxValue;
  Value6:=aValue6/MaxValue;
  Value7:=aValue7/MaxValue;

  // Encode the Q6F16 32-bit value
  result:=(TPasLLMUInt64(ConvertFloat32ToFloat16(MaxValue)) and $ffff) or // Store the scale factor in the lowest bytes as fp16
          ((TPasLLMUInt64(round(Min(Max(32.0-(Value0*32.0),0.0),64.0)) and $3f) shl (16+(0*6))) or // Store the values as a 7-bit signed integers, quantized to the range -64 to 63
           (TPasLLMUInt64(round(Min(Max(32.0-(Value1*32.0),0.0),64.0)) and $3f) shl (16+(1*6))) or
           (TPasLLMUInt64(round(Min(Max(32.0-(Value2*32.0),0.0),64.0)) and $3f) shl (16+(2*6))) or
           (TPasLLMUInt64(round(Min(Max(32.0-(Value3*32.0),0.0),64.0)) and $3f) shl (16+(3*6))) or
           (TPasLLMUInt64(round(Min(Max(32.0-(Value4*32.0),0.0),64.0)) and $3f) shl (16+(4*6))) or
           (TPasLLMUInt64(round(Min(Max(32.0-(Value5*32.0),0.0),64.0)) and $3f) shl (16+(5*6))) or
           (TPasLLMUInt64(round(Min(Max(32.0-(Value6*32.0),0.0),64.0)) and $3f) shl (16+(6*6))) or
           (TPasLLMUInt64(round(Min(Max(32.0-(Value7*32.0),0.0),64.0)) and $3f) shl (16+(7*6))));

  // Done

 end;

end;

// Convert Q7F8 to Float32
// Q7F8 is a quantized format, where 8 values are quantized into 64 bits, 7-bit normalized signed integer per value plus one shared fp8e5m2 scale factor
function ConvertQ7F8ToFloat32(const aValue:TPasLLMUInt64;const aIndex:TPasLLMUInt32):TPasLLMFloat;
begin
 result:=(TPasLLMInt64(TPasLLMUInt64(TPasLLMUInt64(aValue shr (8+((aIndex and 7)*7))) and $7f))-64)* // Get the 7-bit value
         (FP8E5M2ToFloat32Table[aValue and $ff]*-0.015625); // Scale it by the shared fp8e5m2 scale factor and by -0.015625 (6 bits of precision excluding flipped sign bit)
end;

// Convert Float32 to Q7F8
// Q7F8 is a quantized format, where 8 values are quantized into 64 bits, 7-bit normalized signed integer per value plus one shared fp8e5m2 scale factor
function ConvertFloat32ToQ7F8(const aValue0:TPasLLMFloat;
                              const aValue1:TPasLLMFloat;
                              const aValue2:TPasLLMFloat;
                              const aValue3:TPasLLMFloat;
                              const aValue4:TPasLLMFloat;
                              const aValue5:TPasLLMFloat;
                              const aValue6:TPasLLMFloat;
                              const aValue7:TPasLLMFloat):TPasLLMUInt64;
var MaxValue,Value,Value0,Value1,Value2,Value3,Value4,Value5,Value6,Value7:TPasLLMFloat;
begin

 // Find the maximum absolute value among the 8 values
 MaxValue:=abs(aValue0);
 Value:=abs(aValue1);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue2);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue3);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue4);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue5);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue6);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;
 Value:=abs(aValue7);
 if MaxValue<Value then begin
  MaxValue:=Value;
 end;

 // Ensuring that the maximum value has the right rounded quantization range by converting it to FP8E5M2 and back to Float32
 MaxValue:=FP8E5M2ToFloat32Table[ConvertFloat32ToFP8E5M2(MaxValue) and $ff];

 // If the maximum value is zero, we return zero in order to avoid division by zero
 if IsZero(MaxValue) then begin

  // Return zero
  result:=0;

 end else begin

  // Otherwise:

  // Normalize the values by the maximum value
  Value0:=aValue0/MaxValue;
  Value1:=aValue1/MaxValue;
  Value2:=aValue2/MaxValue;
  Value3:=aValue3/MaxValue;
  Value4:=aValue4/MaxValue;
  Value5:=aValue5/MaxValue;
  Value6:=aValue6/MaxValue;
  Value7:=aValue7/MaxValue;

  // Encode the Q7F8 32-bit value
  result:=(TPasLLMUInt64(ConvertFloat32ToFP8E5M2(MaxValue)) and $ff) or // Store the scale factor in the lowest byte as fp8e5m2
          ((TPasLLMUInt64(round(Min(Max(64.0-(Value0*64.0),0.0),127.0)) and $7f) shl (8+(0*7))) or // Store the values as a 7-bit signed integers, quantized to the range -64 to 63
           (TPasLLMUInt64(round(Min(Max(64.0-(Value1*64.0),0.0),127.0)) and $7f) shl (8+(1*7))) or
           (TPasLLMUInt64(round(Min(Max(64.0-(Value2*64.0),0.0),127.0)) and $7f) shl (8+(2*7))) or
           (TPasLLMUInt64(round(Min(Max(64.0-(Value3*64.0),0.0),127.0)) and $7f) shl (8+(3*7))) or
           (TPasLLMUInt64(round(Min(Max(64.0-(Value4*64.0),0.0),127.0)) and $7f) shl (8+(4*7))) or
           (TPasLLMUInt64(round(Min(Max(64.0-(Value5*64.0),0.0),127.0)) and $7f) shl (8+(5*7))) or
           (TPasLLMUInt64(round(Min(Max(64.0-(Value6*64.0),0.0),127.0)) and $7f) shl (8+(6*7))) or
           (TPasLLMUInt64(round(Min(Max(64.0-(Value7*64.0),0.0),127.0)) and $7f) shl (8+(7*7))));

  // Done

 end;

end;

// Generate the lookup tables for FP8E5M2 and FP8E4M3 conversion
procedure GenerateFP8ToFloat32LookUpTables;
var Index,OtherIndex:TPasLLMInt32;
begin

 // Generate the FP8* to Float32 conversion tables
 for Index:=0 to 255 do begin
  FP8E5M2ToFloat32Table[Index]:=ConvertFP8E5M2ToFloat32(TPasLLMUInt8(Index));
  FP8E4M3ToFloat32Table[Index]:=ConvertFP8E4M3ToFloat32(TPasLLMUInt8(Index));
 end;

 // Generate the FP8 multiplication tables
 for Index:=0 to 255 do begin // FP LUT index
  for OtherIndex:=0 to 255 do begin // uint8 => signed int8 => signed int32
   FP8E5M2FP8E5M2MulTable[Index,OtherIndex]:=FP8E5M2ToFloat32Table[TPasLLMUInt8(Index)]*FP8E5M2ToFloat32Table[TPasLLMUInt8(OtherIndex)];
   FP8E5M2Q80MulTable[Index,OtherIndex]:=FP8E5M2ToFloat32Table[TPasLLMUInt8(Index)]*TPasLLMInt32(TPasLLMInt8(TPasLLMUInt8(OtherIndex)));
   FP8E4M3Q80MulTable[Index,OtherIndex]:=FP8E4M3ToFloat32Table[TPasLLMUInt8(Index)]*TPasLLMInt32(TPasLLMInt8(TPasLLMUInt8(OtherIndex)));
  end;
 end;

end;

function DecodeQ40NLValue(const aValue:TPasLLMFloat):TPasLLMFloat; 
begin
 result:=((abs(aValue)*aValue)+aValue)*0.5;
end;

function DecodeQ40NLValueNibble(const aValue:TPasLLMInt32):TPasLLMFloat;
{$ifdef fpc}
const Inv7:TPasLLMFloat=1.0/7.0;
begin
 result:=DecodeQ40NLValue(((aValue and $f)-8)*Inv7);
end;
{$else}
begin
 result:=DecodeQ40NLValue(((aValue and $f)-8)*(1.0/7.0));
end;
{$endif}

function EncodeQ40NLValue(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 result:=(sqrt((8.0*abs(aValue))+1)-1)*0.5;
 if aValue<0.0 then begin
  result:=-result; 
 end; 
end;

function EncodeQ40NLValueNibble(const aValue:TPasLLMFloat):TPasLLMInt32;
begin
 result:=round(EncodeQ40NLValue(aValue)*7.0);
 if result<-7 then begin
  result:=-7;
 end else if result>7 then begin
  result:=7;
 end;
 inc(result,8);
end;

function DecodeQ41NLValue(const aValue:TPasLLMFloat):TPasLLMFloat; 
begin
 result:=abs(aValue)*aValue;
end;

function DecodeQ41NLValueNibble(const aValue:TPasLLMInt32):TPasLLMFloat;
{$ifdef fpc}
const Inv7:TPasLLMFloat=1.0/7.0;
begin
 result:=DecodeQ41NLValue(((aValue and $f)-8)*Inv7);
end;
{$else}
begin
 result:=DecodeQ41NLValue(((aValue and $f)-8)*(1.0/7.0));
end;
{$endif}

function EncodeQ41NLValue(const aValue:TPasLLMFloat):TPasLLMFloat;
begin
 result:=sqrt(abs(aValue));
 if aValue<0.0 then begin
  result:=-result; 
 end; 
end;

function EncodeQ41NLValueNibble(const aValue:TPasLLMFloat):TPasLLMInt32;
begin
 result:=round(EncodeQ41NLValue(aValue)*7.0);
 if result<-7 then begin
  result:=-7;
 end else if result>7 then begin
  result:=7;
 end;
 inc(result,8);
end;

function DecodeQ42NLValue(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMFloat;
begin
 result:=(aValue*(1.0-aCurve))+((abs(aValue)*aValue)*aCurve);
end;

function DecodeQ42NLValueNibble(const aValue:TPasLLMInt32;const aCurve:TPasLLMFloat):TPasLLMFloat;
{$ifdef fpc}
const Inv7:TPasLLMFloat=1.0/7.0;
begin
 result:=DecodeQ42NLValue(((aValue and $f)-8)*Inv7,aCurve);
end;
{$else}
begin
 result:=DecodeQ42NLValue(((aValue and $f)-8)*(1.0/7.0),aCurve);
end;
{$endif}

function EncodeQ42NLValue(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMFloat;
var AbsValue,Sign,Value,Discriminant,b:TPasLLMFloat;
begin
 if abs(aCurve)<1e-6 then begin
  result:=aValue;
 end else begin
  if aValue<0.0 then begin
   AbsValue:=-aValue;
   Sign:=-1.0;
  end else begin
   AbsValue:=aValue;
   Sign:=1.0;
  end;
  if aCurve>=1.0 then begin
   // y = u^2
   Value:=sqrt(AbsValue);
  end else if aCurve<=-1.0 then begin
   // y = 2u - u^2 => u = 1 - sqrt(1 - y)
   Value:=1.0-sqrt(1.0-AbsValue);
  end else begin
   // Curve*Value^2 + (1-Curve)*Value - y = 0
   b:=1.0-aCurve;
   Discriminant:=(b*b)+(4.0*aCurve*AbsValue);
   if Discriminant<0.0 then begin
    Discriminant:=0.0; // guard tiny negatives
   end;
   Value:=(sqrt(Discriminant)-b)/(2.0*aCurve);
   if Value<0.0 then begin
    Value:=0.0;
   end else if Value>1.0 then begin
    Value:=1.0;
   end;
  end;
  result:=Sign*Value;
 end;
end;

function EncodeQ42NLValueNibble(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMInt32;
begin
 result:=round(EncodeQ42NLValue(aValue,aCurve)*7.0);
 if result<-7 then begin
  result:=-7;
 end else if result>7 then begin
  result:=7;
 end;
 inc(result,8);
end;

function DecodeQ43NLValue(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMFloat;
begin
 result:=(aValue*(1.0-aCurve))+((abs(aValue)*aValue)*aCurve);
end;

function DecodeQ43NLValueNibble(const aValue:TPasLLMInt32;const aCurve:TPasLLMFloat):TPasLLMFloat;
{$ifdef fpc}
const Inv7:TPasLLMFloat=1.0/7.0;
begin
 result:=DecodeQ43NLValue(((aValue and $f)-8)*Inv7,aCurve);
end;
{$else}
begin
 result:=DecodeQ43NLValue(((aValue and $f)-8)*(1.0/7.0),aCurve);
end;
{$endif}

function EncodeQ43NLValue(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMFloat;
var AbsValue,Sign,Value,Discriminant,b:TPasLLMFloat;
begin
 if abs(aCurve)<1e-6 then begin
  result:=aValue;
 end else begin
  if aValue<0.0 then begin
   AbsValue:=-aValue;
   Sign:=-1.0;
  end else begin
   AbsValue:=aValue;
   Sign:=1.0;
  end;
  if aCurve>=1.0 then begin
   // y = u^2
   Value:=sqrt(AbsValue);
  end else if aCurve<=-1.0 then begin
   // y = 2u - u^2 => u = 1 - sqrt(1 - y)
   Value:=1.0-sqrt(1.0-AbsValue);
  end else begin
   // Curve*Value^2 + (1-Curve)*Value - y = 0
   b:=1.0-aCurve;
   Discriminant:=(b*b)+(4.0*aCurve*AbsValue);
   if Discriminant<0.0 then begin
    Discriminant:=0.0; // guard tiny negatives
   end;
   Value:=(sqrt(Discriminant)-b)/(2.0*aCurve);
   if Value<0.0 then begin
    Value:=0.0;
   end else if Value>1.0 then begin
    Value:=1.0;
   end;
  end;
  result:=Sign*Value;
 end;
end;

function EncodeQ43NLValueNibble(const aValue:TPasLLMFloat;const aCurve:TPasLLMFloat):TPasLLMInt32;
begin
 result:=round(EncodeQ43NLValue(aValue,aCurve)*7.0);
 if result<-7 then begin
  result:=-7;
 end else if result>7 then begin
  result:=7;
 end;
 inc(result,8);
end;

{ TPasLLMTensor }

constructor TPasLLMTensor.Create(const aDim:TPasLLMInt32;const aDataType:TPasLLMTensorDataType);
var DataTypeData:PPasLLMDataTypeData;
begin
 inherited Create;

 fDataType:=aDataType;

 fSize:=aDim; // Set the size to the given dimension

 DataTypeData:=@PasLLMTensorDataTypes[fDataType];
 if DataTypeData^.GroupSize<>0 then begin
  fDataSize:=(fSize div DataTypeData^.GroupSize)*DataTypeData^.GroupBytes;
 end else begin
  fDataSize:=0;
 end;

 if fDataSize>0 then begin
  fAllocated:=true; // We allocated the quantized tensor
  GetMem(fValues,fDataSize); // Allocate the quantized values
  FillChar(fValues^,fDataSize,#0);
 end else begin
  fAllocated:=false;
  fValues:=nil;
 end;

end;

constructor TPasLLMTensor.Create(const aQ:PPasLLMInt8Array;const aSize:TPasLLMSizeInt;const aDataType:TPasLLMTensorDataType);
var DataTypeData:PPasLLMDataTypeData;
begin
 inherited Create;

 fDataType:=aDataType;

 fSize:=aSize; // Set the size to the given size

 DataTypeData:=@PasLLMTensorDataTypes[fDataType];
 if DataTypeData^.GroupSize<>0 then begin
  fDataSize:=(fSize div DataTypeData^.GroupSize)*DataTypeData^.GroupBytes;
 end else begin
  fDataSize:=0;
 end;

 fAllocated:=false; // We did not allocate the quantized tensor, it was passed in

 fValues:=aQ; // Set the quantized values to the given pointer

end;

constructor TPasLLMTensor.Create(const aRawPointer:Pointer;const aDataType:TPasLLMTensorDataType;const aDimensions:array of TPasLLMSizeInt);
var Index,Dimension:TPasLLMSizeInt;
    DataTypeData:PPasLLMDataTypeData;
begin
 inherited Create;

 fDataType:=aDataType;

 fAllocated:=false;

 if length(aDimensions)>0 then begin
  fSize:=1;
  for Index:=0 to length(aDimensions)-1 do begin
   Dimension:=aDimensions[Index];
   if Dimension>0 then begin
    fSize:=fSize*Dimension;
   end;
  end;
 end else begin
  fSize:=0;
 end;

 DataTypeData:=@PasLLMTensorDataTypes[fDataType];
 if DataTypeData^.GroupSize<>0 then begin
  fDataSize:=(fSize div DataTypeData^.GroupSize)*DataTypeData^.GroupBytes;
 end else begin
  fDataSize:=0;
 end;

 fValues:=aRawPointer;

end;

destructor TPasLLMTensor.Destroy;
begin
 if fAllocated then begin
  FreeMem(fValues); // Free the quantized values if we allocated them
 end;
 fValues:=nil;
 inherited Destroy;
end;

procedure TPasLLMTensor.Reset;
begin
 if fAllocated then begin
  FillChar(fValues^,fDataSize,#0);
 end;
end;

{$ifdef cpuamd64}
// Needs AVX2 and F16C
procedure AMD64DequantizeQ3F8(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign32xUInt8=record
      Values:array[0..31] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
     TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
     TAlign4xUInt32=record
      Values:array[0..3] of TPasLLMUInt32;
     end {$ifndef fpc}align 16{$endif};
const LCPI1_0:TAlign32xUInt8=(Values:(0,1,4,5,8,9,12,13,0,0,0,0,0,0,0,0,16,17,20,21,24,25,28,29,0,0,0,0,0,0,0,0));
      LCPI1_1:TPasLLMUInt32=TPasLLMUInt32($be800000);
      LCPI1_2:TPasLLMUInt32=TPasLLMUInt32(7);
      LCPI1_3:TPasLLMUInt32=TPasLLMUInt32(4294967292);
      LCPI1_4:TAlign4xUInt32=(Values:(8,11,14,17));
      LCPI1_6:TAlign4xUInt32=(Values:(20,23,0,0));
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB1_9
  push rsi
  sub rsp, 256
  vmovaps dqword ptr [rsp + 240], xmm15
  vmovaps dqword ptr [rsp + 224], xmm14
  vmovaps dqword ptr [rsp + 208], xmm13
  vmovaps dqword ptr [rsp + 192], xmm12
  vmovaps dqword ptr [rsp + 176], xmm11
  vmovaps dqword ptr [rsp + 160], xmm10
  vmovaps dqword ptr [rsp + 144], xmm9
  vmovaps dqword ptr [rsp + 128], xmm8
  vmovaps dqword ptr [rsp + 112], xmm7
  vmovaps dqword ptr [rsp + 96], xmm6
  mov eax, r8d
  cmp r8d, 57
  jae @LBB1_3
  xor r8d, r8d
  jmp @LBB1_6
@LBB1_3:
  lea r9, [rax - 1]
  shr r9, 3
  inc r9
  mov r10, r9
  and r10, -8
  lea r8, [8*r10]
  xor r11d, r11d
  vpbroadcastd ymm1, dword ptr [rip + LCPI1_2]
  vpbroadcastd ymm3, dword ptr [rip + LCPI1_3]
  mov rsi, rcx
@LBB1_4:
  vmovdqu ymm0, yword ptr [rdx + 4*r11]
  vpshufb ymm4, ymm0, yword ptr [rip + LCPI1_0]
  vpermq ymm4, ymm4, 232
  vpsllw xmm4, xmm4, 8
  vcvtph2ps ymm4, xmm4
  vbroadcastss ymm2, dword ptr [rip + LCPI1_1]
  vmulps ymm8, ymm4, ymm2
  vpsrld ymm4, ymm0, 26
  vpand ymm6, ymm4, ymm1
  vpsrld ymm7, ymm0, 29
  vpsrld ymm4, ymm0, 20
  vpsrld ymm5, ymm0, 23
  vpand ymm5, ymm5, ymm1
  vpand ymm4, ymm4, ymm1
  vpaddd ymm4, ymm4, ymm3
  vpaddd ymm5, ymm5, ymm3
  vcvtdq2ps ymm5, ymm5
  vcvtdq2ps ymm4, ymm4
  vmulps ymm4, ymm8, ymm4
  vmulps ymm5, ymm8, ymm5
  vpaddd ymm7, ymm7, ymm3
  vpaddd ymm6, ymm6, ymm3
  vcvtdq2ps ymm9, ymm6
  vcvtdq2ps ymm6, ymm7
  vmulps ymm6, ymm8, ymm6
  vmulps ymm7, ymm8, ymm9
  vpsrld ymm9, ymm0, 14
  vpsrld ymm10, ymm0, 17
  vpsrld ymm11, ymm0, 8
  vpsrld ymm0, ymm0, 11
  vpand ymm0, ymm0, ymm1
  vpand ymm11, ymm11, ymm1
  vpand ymm10, ymm10, ymm1
  vpand ymm9, ymm9, ymm1
  vpaddd ymm9, ymm9, ymm3
  vpaddd ymm10, ymm10, ymm3
  vpaddd ymm11, ymm11, ymm3
  vpaddd ymm0, ymm0, ymm3
  vcvtdq2ps ymm0, ymm0
  vcvtdq2ps ymm11, ymm11
  vcvtdq2ps ymm10, ymm10
  vcvtdq2ps ymm9, ymm9
  vmulps ymm9, ymm8, ymm9
  vmulps ymm10, ymm8, ymm10
  vmulps ymm11, ymm8, ymm11
  vmulps ymm12, ymm8, ymm0
  vunpcklps ymm0, ymm7, ymm6
  vshufps ymm8, ymm5, ymm4, 17
  vshufps ymm0, ymm8, ymm0, 226
  vshufps ymm8, ymm12, ymm11, 17
  vextractf128 xmm8, ymm8, 1
  vshufps ymm13, ymm10, ymm9, 17
  vshufps ymm13, ymm13, ymm13, 226
  vpermpd ymm13, ymm13, 170
  vshufps xmm8, xmm8, xmm13, 226
  vblendps ymm0, ymm0, ymm8, 15
  vmovups yword ptr [rsp + 64], ymm0
  vunpckhps ymm0, ymm7, ymm6
  vshufps ymm13, ymm5, ymm4, 51
  vshufps ymm0, ymm13, ymm0, 226
  vshufps ymm13, ymm12, ymm11, 51
  vextractf128 xmm13, ymm13, 1
  vshufps ymm14, ymm10, ymm9, 51
  vshufps ymm14, ymm14, ymm14, 226
  vpermpd ymm14, ymm14, 170
  vshufps xmm13, xmm13, xmm14, 226
  vblendps ymm0, ymm0, ymm13, 15
  vmovups yword ptr [rsp + 32], ymm0
  vmovlhps xmm0, xmm10, xmm9
  vunpcklps xmm14, xmm11, xmm12
  vshufps xmm0, xmm14, xmm0, 36
  vunpcklps xmm14, xmm4, xmm5
  vinsertf128 ymm14, ymm0, xmm14, 1
  vmovlhps xmm15, xmm6, xmm7
  vshufps xmm15, xmm15, xmm15, 36
  vinsertf128 ymm15, ymm0, xmm15, 1
  vblendps ymm14, ymm14, ymm15, 192
  vblendps ymm0, ymm14, ymm0, 15
  vmovups yword ptr [rsp], ymm0
  vunpckhps xmm0, xmm9, xmm10
  vshufps xmm15, xmm12, xmm11, 51
  vshufps xmm0, xmm15, xmm0, 226
  vunpckhps xmm15, xmm7, xmm6
  vinsertf128 ymm15, ymm0, xmm15, 1
  vshufps xmm2, xmm5, xmm4, 51
  vshufps xmm2, xmm2, xmm2, 226
  vinsertf128 ymm2, ymm0, xmm2, 1
  vblendps ymm2, ymm2, ymm15, 192
  vblendps ymm15, ymm2, ymm0, 15
  vunpcklpd ymm0, ymm6, ymm7
  vunpcklps ymm2, ymm4, ymm5
  vshufps ymm0, ymm2, ymm0, 36
  vunpcklps ymm2, ymm11, ymm12
  vextractf128 xmm2, ymm2, 1
  vunpcklps ymm8, ymm9, ymm10
  vpermpd ymm8, ymm8, 170
  vblendps xmm2, xmm8, xmm2, 3
  vblendps ymm0, ymm0, ymm2, 15
  vunpckhpd ymm2, ymm6, ymm7
  vunpckhps ymm8, ymm4, ymm5
  vshufps ymm2, ymm8, ymm2, 36
  vunpckhps ymm8, ymm11, ymm12
  vextractf128 xmm8, ymm8, 1
  vunpckhps ymm13, ymm9, ymm10
  vpermpd ymm13, ymm13, 170
  vblendps xmm8, xmm13, xmm8, 3
  vblendps ymm2, ymm2, ymm8, 15
  vinsertps xmm8, xmm12, xmm11, 76
  vunpcklps xmm13, xmm9, xmm10
  vblendps xmm8, xmm13, xmm8, 3
  vunpcklps xmm13, xmm7, xmm6
  vinsertf128 ymm13, ymm0, xmm13, 1
  vinsertps xmm14, xmm5, xmm4, 76
  vinsertf128 ymm14, ymm0, xmm14, 1
  vblendps ymm13, ymm14, ymm13, 192
  vblendps ymm8, ymm13, ymm8, 15
  vunpckhps xmm11, xmm11, xmm12
  vinsertps xmm9, xmm9, xmm10, 179
  vblendps xmm9, xmm9, xmm11, 3
  vinsertps xmm6, xmm7, xmm6, 179
  vunpckhps xmm4, xmm4, xmm5
  vinsertf128 ymm5, ymm0, xmm6, 1
  vinsertf128 ymm4, ymm0, xmm4, 1
  vblendps ymm4, ymm4, ymm5, 192
  vblendps ymm4, ymm4, ymm9, 15
  vmovups yword ptr [rsi + 64], ymm4
  vmovups yword ptr [rsi + 32], ymm8
  vmovups yword ptr [rsi + 192], ymm2
  vmovups yword ptr [rsi + 128], ymm0
  vmovups yword ptr [rsi + 96], ymm15
  vmovups ymm0, yword ptr [rsp]
  vmovups yword ptr [rsi], ymm0
  vmovups ymm0, yword ptr [rsp + 32]
  vmovups yword ptr [rsi + 224], ymm0
  vmovups ymm0, yword ptr [rsp + 64]
  vmovups yword ptr [rsi + 160], ymm0
  add r11, 8
  add rsi, 256
  cmp r10, r11
  jne @LBB1_4
  cmp r9, r10
  je @LBB1_8
@LBB1_6:
  mov r9, r8
  shr r9, 1
  add rdx, r9
  vmovss xmm0, dword ptr [rip + LCPI1_1]
  vmovdqu xmm1, dqword ptr [rip + LCPI1_4]
  vmovq xmm2, qword ptr [rip + LCPI1_6]
  vpbroadcastd ymm3, dword ptr [rip + LCPI1_2]
  vpbroadcastd ymm4, dword ptr [rip + LCPI1_3]
@LBB1_7:
  mov r9d, dword ptr [rdx]
  vmovd xmm5, r9d
  vpbroadcastd ymm5, xmm5
  vpslld xmm6, xmm5, 8
  vcvtph2ps xmm6, xmm6
  vmulss xmm6, xmm6, xmm0
  shr r9d, 26
  vpsrlvd xmm7, xmm5, xmm1
  vpsrlvd xmm8, xmm5, xmm2
  vmovd xmm9, r9d
  vpbroadcastd ymm9, xmm9
  vpblendd ymm7, ymm9, ymm7, 15
  vpbroadcastq ymm8, xmm8
  vpblendd ymm7, ymm7, ymm8, 48
  vpand ymm7, ymm7, ymm3
  vpsrld ymm5, ymm5, 29
  vpblendd ymm5, ymm7, ymm5, 128
  vpaddd ymm5, ymm5, ymm4
  vcvtdq2ps ymm5, ymm5
  vbroadcastss ymm6, xmm6
  vmulps ymm5, ymm6, ymm5
  vmovups yword ptr [rcx + 4*r8], ymm5
  add r8, 8
  add rdx, 4
  cmp r8, rax
  jb @LBB1_7
@LBB1_8:
  vmovaps xmm6, dqword ptr [rsp + 96]
  vmovaps xmm7, dqword ptr [rsp + 112]
  vmovaps xmm8, dqword ptr [rsp + 128]
  vmovaps xmm9, dqword ptr [rsp + 144]
  vmovaps xmm10, dqword ptr [rsp + 160]
  vmovaps xmm11, dqword ptr [rsp + 176]
  vmovaps xmm12, dqword ptr [rsp + 192]
  vmovaps xmm13, dqword ptr [rsp + 208]
  vmovaps xmm14, dqword ptr [rsp + 224]
  vmovaps xmm15, dqword ptr [rsp + 240]
  add rsp, 256
  pop rsi
@LBB1_9:
  vzeroupper
 end;
{$endif}

procedure PascalDequantizeQ3F8(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index,BaseIndex:TPasLLMSizeInt;
    QValue:TPasLLMUInt32;
    Scale:TPasLLMFloat;
begin
 for Index:=0 to (aCount shr 3)-1 do begin
  QValue:=PPasLLMUInt32Array(aQ)^[Index];
  BaseIndex:=Index shl 3;
  Scale:=FP8E5M2ToFloat32Table[QValue and $ff]*-0.25;
  PPasLLMFloatArray(aX)^[BaseIndex+0]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(0*3)))) and $7)-4)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+1]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(1*3)))) and $7)-4)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+2]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(2*3)))) and $7)-4)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+3]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(3*3)))) and $7)-4)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+4]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(4*3)))) and $7)-4)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+5]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(5*3)))) and $7)-4)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+6]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(6*3)))) and $7)-4)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+7]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(7*3)))) and $7)-4)*Scale;
 end;
end;

procedure PascalDequantizeQ6F16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index,BaseIndex:TPasLLMSizeInt;
    QValue:TPasLLMUInt64;
    Scale:TPasLLMFloat;
begin
 for Index:=0 to (aCount shr 3)-1 do begin
  QValue:=PPasLLMUInt64Array(aQ)^[Index];
  BaseIndex:=Index shl 3;
  Scale:=ConvertFloat16ToFloat32(QValue and $ffff)*-0.03125;
  PPasLLMFloatArray(aX)^[BaseIndex+0]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (16+(0*6)))) and $3f)-32)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+1]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (16+(1*6)))) and $3f)-32)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+2]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (16+(2*6)))) and $3f)-32)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+3]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (16+(3*6)))) and $3f)-32)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+4]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (16+(4*6)))) and $3f)-32)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+5]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (16+(5*6)))) and $3f)-32)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+6]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (16+(6*6)))) and $3f)-32)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+7]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (16+(7*6)))) and $3f)-32)*Scale;
 end;
end;

procedure PascalDequantizeQ7F8(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index,BaseIndex:TPasLLMSizeInt;
    QValue:TPasLLMUInt64;
    Scale:TPasLLMFloat;
begin
 for Index:=0 to (aCount shr 3)-1 do begin
  QValue:=PPasLLMUInt64Array(aQ)^[Index];
  BaseIndex:=Index shl 3;
  Scale:=FP8E5M2ToFloat32Table[QValue and $ff]*-0.015625;
  PPasLLMFloatArray(aX)^[BaseIndex+0]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(0*7)))) and $7f)-64)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+1]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(1*7)))) and $7f)-64)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+2]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(2*7)))) and $7f)-64)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+3]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(3*7)))) and $7f)-64)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+4]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(4*7)))) and $7f)-64)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+5]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(5*7)))) and $7f)-64)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+6]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(6*7)))) and $7f)-64)*Scale;
  PPasLLMFloatArray(aX)^[BaseIndex+7]:=((TPasLLMInt32(TPasLLMUInt32(QValue shr (8+(7*7)))) and $7f)-64)*Scale;
 end;
end;

procedure PascalDequantizeF8E4M3(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  PPasLLMFloatArray(aX)^[Index]:=FP8E4M3ToFloat32Table[PPasLLMUInt8Array(aQ)^[Index]];
 end;
end; 

{$ifdef cpuamd64}
procedure AMD64DequantizeQ40(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
 cmp r8d, 31
 jle @L11
 sub rsp, 104
 mov eax, 252645135
 mov r9, rcx
 sar r8d, 5
 vmovaps dqword ptr [rsp+16], xmm7
 vmovd xmm7, eax
 mov rcx, rdx
 xor r10d, r10d
 mov eax, -117901064
 vmovaps dqword ptr [rsp], xmm6
 vxorps xmm4, xmm4, xmm4
 vpbroadcastd xmm7, xmm7
 vmovd xmm6, eax
 vmovaps dqword ptr [rsp+32], xmm8
 vmovaps dqword ptr [rsp+48], xmm9
 vpbroadcastd xmm6, xmm6
 vmovaps dqword ptr [rsp+64], xmm10
 vmovaps dqword ptr [rsp+80], xmm11
 jmp @L6
@L7:
 vmovdqu xmm1, dqword ptr [rcx]
 vbroadcastss xmm2, xmm0
 add r10d, 1
 add rcx, 18
 vpsrlw xmm0, xmm1, 4
 vpand xmm1, xmm1, xmm7
 vpand xmm0, xmm7, xmm0
 vpaddb xmm1, xmm1, xmm6
 vpaddb xmm0, xmm0, xmm6
 vpmovsxbw xmm10, xmm1
 vpmovsxbw xmm3, xmm0
 vpsrldq xmm0, xmm0, 8
 vpmovsxwd xmm11, xmm10
 vpmovsxbw xmm0, xmm0
 vpsrldq xmm1, xmm1, 8
 vpmovsxwd xmm8, xmm3
 vcvtdq2ps xmm11, xmm11
 vpmovsxwd xmm5, xmm0
 vpsrldq xmm9, xmm0, 8
 vpmovsxbw xmm0, xmm1
 vcvtdq2ps xmm8, xmm8
 vpsrldq xmm1, xmm10, 8
 vpsrldq xmm3, xmm3, 8
 vpmovsxwd xmm10, xmm0
 vcvtdq2ps xmm5, xmm5
 vmulps xmm8, xmm8, xmm2
 vpmovsxwd xmm3, xmm3
 vpmovsxwd xmm1, xmm1
 vcvtdq2ps xmm10, xmm10
 vmulps xmm11, xmm11, xmm2
 vpsrldq xmm0, xmm0, 8
 vcvtdq2ps xmm3, xmm3
 vcvtdq2ps xmm1, xmm1
 vmulps xmm3, xmm3, xmm2
 vpmovsxwd xmm9, xmm9
 vpmovsxwd xmm0, xmm0
 vmulps xmm1, xmm1, xmm2
 vcvtdq2ps xmm9, xmm9
 vcvtdq2ps xmm0, xmm0
 vmulps xmm5, xmm5, xmm2
 vmulps xmm10, xmm10, xmm2
 vmulps xmm9, xmm9, xmm2
 vmulps xmm0, xmm0, xmm2
 vunpcklps xmm2, xmm11, xmm8
 vunpckhps xmm11, xmm11, xmm8
 vmovups dqword ptr [rax], xmm2
 vunpcklps xmm2, xmm1, xmm3
 vunpckhps xmm1, xmm1, xmm3
 vmovups dqword ptr [rax+48], xmm1
 vunpcklps xmm1, xmm10, xmm5
 vunpckhps xmm10, xmm10, xmm5
 vmovups dqword ptr [rax+16], xmm11
 vmovups dqword ptr [rax+64], xmm1
 vunpcklps xmm1, xmm0, xmm9
 vunpckhps xmm0, xmm0, xmm9
 vmovups dqword ptr [rax+32], xmm2
 vmovups dqword ptr [rax+80], xmm10
 vmovups dqword ptr [rax+96], xmm1
 vmovups dqword ptr [rax+112], xmm0
 cmp r8d, r10d
 jle @L15
@L6:
 vpxor xmm5, xmm5, xmm5
 vpinsrw xmm0, xmm5, word ptr [rcx+16], 0
 lea rdx, [rcx+16]
 mov rax, r9
 sub r9, -128
 vcvtph2ps xmm0, xmm0
 cmp rax, rdx
 jnb @L7
 cmp rcx, r9
 jnb @L7
 movzx edx, byte ptr [rcx]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+4], xmm1
 movzx edx, byte ptr [rcx+1]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+8], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+12], xmm1
 movzx edx, byte ptr [rcx+2]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+16], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+20], xmm1
 movzx edx, byte ptr [rcx+3]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+24], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+28], xmm1
 movzx edx, byte ptr [rcx+4]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+32], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+36], xmm1
 movzx edx, byte ptr [rcx+5]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+40], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+44], xmm1
 movzx edx, byte ptr [rcx+6]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+48], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+52], xmm1
 movzx edx, byte ptr [rcx+7]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+56], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+60], xmm1
 movzx edx, byte ptr [rcx+8]
 mov r11d, edx
 and r11d, 15
 shr dl, 4
 sub r11d, 8
 movzx edx, dl
 vcvtsi2ss xmm1, xmm4, r11d
 sub edx, 8
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+64], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+68], xmm1
 movzx edx, byte ptr [rcx+9]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+72], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+76], xmm1
 movzx edx, byte ptr [rcx+10]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+80], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+84], xmm1
 movzx edx, byte ptr [rcx+11]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+88], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+92], xmm1
 movzx edx, byte ptr [rcx+12]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+96], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+100], xmm1
 movzx edx, byte ptr [rcx+13]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+104], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+108], xmm1
 movzx edx, byte ptr [rcx+14]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+112], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+116], xmm1
 movzx edx, byte ptr [rcx+15]
 mov r11d, edx
 shr dl, 4
 and r11d, 15
 movzx edx, dl
 sub r11d, 8
 sub edx, 8
 add r10d, 1
 add rcx, 18
 vcvtsi2ss xmm1, xmm4, r11d
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+120], xmm1
 vcvtsi2ss xmm1, xmm4, edx
 vmulss xmm1, xmm1, xmm0
 vmovss dword ptr [rax+124], xmm1
 cmp r8d, r10d
 jg @L6
@L15:
 vmovaps xmm6, dqword ptr [rsp]
 vmovaps xmm7, dqword ptr [rsp+16]
 vmovaps xmm8, dqword ptr [rsp+32]
 vmovaps xmm9, dqword ptr [rsp+48]
 vmovaps xmm10, dqword ptr [rsp+64]
 vmovaps xmm11, dqword ptr [rsp+80]
 add rsp, 104
@L11:
end;
{$endif}

procedure PascalDequantizeQ40(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
      HalfGroupSize=GroupSize shr 1; // Half group size for quantization
var CountGroups,GroupIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloat;
    QGroup:PPasLLMUInt8Array;
    QValue:TPasLLMUInt8;
    Scale:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize;
 for GroupIndex:=0 to CountGroups-1 do begin
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*(HalfGroupSize+2)]);
  Scale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@QGroup^[HalfGroupSize]))^);
  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[GroupIndex*GroupSize]);
  for Index:=0 to HalfGroupSize-1 do begin
   QValue:=QGroup^[Index];
   XGroup^:=(((TPasLLMInt8(QValue and $f))-8)*Scale); inc(XGroup);
   XGroup^:=(((TPasLLMInt8(QValue shr 4))-8)*Scale); inc(XGroup);
  end;
 end;
end;

{$ifdef cpuamd64}
procedure AMD64DequantizeQ40NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};    
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_1:TAlign16xUInt8=(Values:(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15));
      LCPI0_2:TAlign16xUInt8=(Values:(129,129,155,178,199,217,233,246,0,10,23,39,57,78,101,127));
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d, 32
  jl @LBB0_4
  sub rsp, 40
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  add rcx, 96
  shr r8d, 4
  and r8d, -2
  lea rax, [r8 + 8*r8]
  xor r8d, r8d
  vmovd xmm0, dword ptr [rip + LCPI0_0]
  vmovdqu xmm1, dqword ptr [rip + LCPI0_1]
  vmovdqu xmm2, dqword ptr [rip + LCPI0_2]
@LBB0_2:
  vpinsrw xmm3, xmm0, word ptr [rdx + r8 + 16], 0
  vcvtph2ps xmm3, xmm3
  vmulss xmm3, xmm3, xmm0
  vbroadcastss ymm3, xmm3
  vmovdqu xmm4, dqword ptr [rdx + r8]
  vpsrlw xmm5, xmm4, 4
  vpand xmm4, xmm4, xmm1
  vpshufb xmm4, xmm2, xmm4
  vpand xmm5, xmm5, xmm1
  vpshufb xmm5, xmm2, xmm5
  vpunpcklbw xmm6, xmm4, xmm5
  vpunpckhbw xmm4, xmm4, xmm5
  vpmovsxbw ymm5, xmm6
  vpmovsxbw ymm4, xmm4
  vpmovsxwd ymm6, xmm5
  vcvtdq2ps ymm6, ymm6
  vextracti128 xmm5, ymm5, 1
  vpmovsxwd ymm5, xmm5
  vcvtdq2ps ymm5, ymm5
  vpmovsxwd ymm7, xmm4
  vcvtdq2ps ymm7, ymm7
  vextracti128 xmm4, ymm4, 1
  vpmovsxwd ymm4, xmm4
  vcvtdq2ps ymm4, ymm4
  vmulps ymm6, ymm3, ymm6
  vmovups yword ptr [rcx - 96], ymm6
  vmulps ymm5, ymm3, ymm5
  vmovups yword ptr [rcx - 64], ymm5
  vmulps ymm5, ymm3, ymm7
  vmovups yword ptr [rcx - 32], ymm5
  vmulps ymm3, ymm3, ymm4
  vmovups yword ptr [rcx], ymm3
  sub rcx, -128
  add r8, 18
  cmp rax, r8
  jne @LBB0_2
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  add rsp, 40
@LBB0_4:
  vzeroupper
end;
{$endif}

procedure PascalDequantizeQ40NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
      HalfGroupSize=GroupSize shr 1; // Half group size for quantization
var CountGroups,GroupIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloat;
    QGroup:PPasLLMUInt8Array;
    QValue:TPasLLMUInt8;
    Scale:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize;
 for GroupIndex:=0 to CountGroups-1 do begin
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*(HalfGroupSize+2)]);
  Scale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@QGroup^[HalfGroupSize]))^)*Q40NLInverseScale;
  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[GroupIndex*GroupSize]);
  for Index:=0 to HalfGroupSize-1 do begin
   QValue:=QGroup^[Index];
   XGroup^:=Q40NLLookUpTable[QValue and $f]*Scale; inc(XGroup);
   XGroup^:=Q40NLLookUpTable[QValue shr 4]*Scale; inc(XGroup);
  end;
 end;
end;

{$ifdef cpuamd64}
procedure AMD64DequantizeQ41NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif}; 
     TAlign16xInt8=record
      Values:array[0..15] of TPasLLMInt8;
     end {$ifndef fpc}align 16{$endif};    
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_1:TAlign16xUInt8=(Values:(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15));
      LCPI0_2:TAlign16xInt8=(Values:(-127,-127,-93,-65,-41,-23,-10,-3,0,3,10,23,41,65,93,127));
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d, 32
  jl @LBB0_4
  sub rsp, 40
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  add rcx, 96
  shr r8d, 4
  and r8d, -2
  lea rax, [r8 + 8*r8]
  xor r8d, r8d
  vmovd xmm0, dword ptr [rip + LCPI0_0]
  vmovdqu xmm1, dqword ptr [rip + LCPI0_1]
  vmovdqu xmm2, dqword ptr [rip + LCPI0_2]
@LBB0_2:
  vpinsrw xmm3, xmm0, word ptr [rdx + r8 + 16], 0
  vcvtph2ps xmm3, xmm3
  vmulss xmm3, xmm3, xmm0
  vbroadcastss ymm3, xmm3
  vmovdqu xmm4, dqword ptr [rdx + r8]
  vpsrlw xmm5, xmm4, 4
  vpand xmm4, xmm4, xmm1
  vpshufb xmm4, xmm2, xmm4
  vpand xmm5, xmm5, xmm1
  vpshufb xmm5, xmm2, xmm5
  vpunpcklbw xmm6, xmm4, xmm5
  vpunpckhbw xmm4, xmm4, xmm5
  vpmovsxbw ymm5, xmm6
  vpmovsxbw ymm4, xmm4
  vpmovsxwd ymm6, xmm5
  vcvtdq2ps ymm6, ymm6
  vextracti128 xmm5, ymm5, 1
  vpmovsxwd ymm5, xmm5
  vcvtdq2ps ymm5, ymm5
  vpmovsxwd ymm7, xmm4
  vcvtdq2ps ymm7, ymm7
  vextracti128 xmm4, ymm4, 1
  vpmovsxwd ymm4, xmm4
  vcvtdq2ps ymm4, ymm4
  vmulps ymm6, ymm3, ymm6
  vmovups yword ptr [rcx - 96], ymm6
  vmulps ymm5, ymm3, ymm5
  vmovups yword ptr [rcx - 64], ymm5
  vmulps ymm5, ymm3, ymm7
  vmovups yword ptr [rcx - 32], ymm5
  vmulps ymm3, ymm3, ymm4
  vmovups yword ptr [rcx], ymm3
  sub rcx, -128
  add r8, 18
  cmp rax, r8
  jne @LBB0_2
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  add rsp, 40
@LBB0_4:
  vzeroupper
end;
{$endif}

procedure PascalDequantizeQ41NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
      HalfGroupSize=GroupSize shr 1; // Half group size for quantization
var CountGroups,GroupIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloat;
    QGroup:PPasLLMUInt8Array;
    QValue:TPasLLMUInt8;
    Scale:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize;
 for GroupIndex:=0 to CountGroups-1 do begin
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*(HalfGroupSize+2)]);
  Scale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@QGroup^[HalfGroupSize]))^)*Q41NLInverseScale;
  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[GroupIndex*GroupSize]);
  for Index:=0 to HalfGroupSize-1 do begin
   QValue:=QGroup^[Index];
   XGroup^:=Q41NLLookUpTable[QValue and $f]*Scale; inc(XGroup);
   XGroup^:=Q41NLLookUpTable[QValue shr 4]*Scale; inc(XGroup);
  end;
 end;
end;

{$ifdef cpuamd64}
procedure AMD64DequantizeQ42NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif}; 
     TAlign16xInt8=record
      Values:array[0..15] of TPasLLMInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($3e124925); // 0.145
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($7fffffff); // mask for andps
      LCPI0_2:TAlign16xUInt8=(Values:(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15));
      LCPI0_6:TPasLLMUInt8=TPasLLMUInt8(248); // 15 for addition
{$ifdef fpc}{$pop}{$endif}     
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d, 32
  jl @LBB0_4
  sub rsp, 136
  vmovaps dqword ptr [rsp + 112], xmm13
  vmovaps dqword ptr [rsp + 96], xmm12
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  add rcx, 96
  shr r8d, 4
  and r8d, -2
  lea rax, [r8 + 8*r8]
  xor r8d, r8d
  vmovss xmm0, dword ptr [rip + LCPI0_0]
  vmovss xmm1, dword ptr [rip + LCPI0_1]
  vmovdqu xmm2, dqword ptr [rip + LCPI0_2]
  vpbroadcastb ymm3, byte ptr [rip + LCPI0_6]
  vbroadcastss ymm4, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm5, dword ptr [rip + LCPI0_5]
@LBB0_2:
  movsx r9d, byte ptr [rdx + r8 + 17]
  vcvtsi2ss xmm6, xmm15, r9d
  vmulss xmm6, xmm6, xmm0
  vbroadcastss ymm7, xmm6
  vsubss xmm6, xmm1, xmm6
  vbroadcastss ymm6, xmm6
  vmovdqu xmm8, dqword ptr [rdx + r8]
  vpsrlw xmm9, xmm8, 4
  vpand xmm8, xmm8, xmm2
  vpand xmm9, xmm9, xmm2
  vpunpckhbw xmm10, xmm8, xmm9
  vpunpcklbw xmm8, xmm8, xmm9
  vinserti128 ymm8, ymm8, xmm10, 1
  vpaddb ymm8, ymm8, ymm3
  vextracti128 xmm9, ymm8, 1
  vpshufd xmm10, xmm8, 238
  vpmovsxbd ymm8, xmm8
  vcvtdq2ps ymm8, ymm8
  vpmovsxbd ymm10, xmm10
  vcvtdq2ps ymm10, ymm10
  vpmovsxbd ymm11, xmm9
  vcvtdq2ps ymm11, ymm11
  vmulps ymm8, ymm8, ymm4
  vmulps ymm10, ymm10, ymm4
  vmulps ymm11, ymm11, ymm4
  vandps ymm12, ymm8, ymm5
  vmulps ymm13, ymm8, ymm7
  vmulps ymm12, ymm13, ymm12
  vandps ymm13, ymm10, ymm5
  vfmadd231ps ymm12, ymm6, ymm8
  vmulps ymm8, ymm10, ymm7
  vmulps ymm8, ymm8, ymm13
  vandps ymm13, ymm11, ymm5
  vfmadd231ps ymm8, ymm6, ymm10
  vmulps ymm10, ymm11, ymm7
  vmulps ymm10, ymm10, ymm13
  vpshufd xmm9, xmm9, 238
  vpmovsxbd ymm9, xmm9
  vcvtdq2ps ymm9, ymm9
  vmulps ymm9, ymm9, ymm4
  vfmadd231ps ymm10, ymm6, ymm11
  vandps ymm11, ymm9, ymm5
  vmulps ymm7, ymm9, ymm7
  vmulps ymm7, ymm11, ymm7
  vfmadd231ps ymm7, ymm6, ymm9
  movzx r9d, byte ptr [rdx + r8 + 16]
  vmovd xmm6, r9d
  vpslld xmm6, xmm6, 8
  vcvtph2ps xmm6, xmm6
  vbroadcastss ymm6, xmm6
  vmulps ymm9, ymm12, ymm6
  vmulps ymm8, ymm8, ymm6
  vmulps ymm10, ymm10, ymm6
  vmulps ymm6, ymm7, ymm6
  vmovups yword ptr [rcx - 96], ymm9
  vmovups yword ptr [rcx - 64], ymm8
  vmovups yword ptr [rcx - 32], ymm10
  vmovups yword ptr [rcx], ymm6
  sub rcx, -128
  add r8, 18
  cmp rax, r8
  jne @LBB0_2
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  vmovaps xmm12, dqword ptr [rsp + 96]
  vmovaps xmm13, dqword ptr [rsp + 112]
  add rsp, 136
@LBB0_4:
  vzeroupper
end;
{$endif}

procedure PascalDequantizeQ42NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
      HalfGroupSize=GroupSize shr 1; // Half group size for quantization
      OneOver127=1.0/127.0;
var CountGroups,GroupIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloat;
    QGroup:PPasLLMUInt8Array;
    QValue:TPasLLMUInt8;
    QScale,QCurve:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize;
 for GroupIndex:=0 to CountGroups-1 do begin
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*(HalfGroupSize+2)]);
  QScale:=FP8E5M2ToFloat32Table[PPasLLMUInt8(Pointer(@QGroup^[HalfGroupSize]))^];
  QCurve:=PPasLLMInt8(Pointer(@QGroup^[HalfGroupSize+1]))^*OneOver127;
  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[GroupIndex*GroupSize]);
  for Index:=0 to HalfGroupSize-1 do begin
   QValue:=QGroup^[Index];
   XGroup^:=DecodeQ42NLValueNibble(QValue and $f,QCurve)*QScale;
   inc(XGroup);
   XGroup^:=DecodeQ42NLValueNibble(QValue shr 4,QCurve)*QScale;
   inc(XGroup);
  end;
 end;
end;

{$ifdef cpuamd64}
procedure AMD64DequantizeQ43NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif}; 
     TAlign16xInt8=record
      Values:array[0..15] of TPasLLMInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($3e124925);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($7fffffff); // mask for andps
      LCPI0_2:TAlign16xUInt8=(Values:(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15));
      LCPI0_6:TPasLLMUInt8=TPasLLMUInt8(248); // 15 for addition
{$ifdef fpc}{$pop}{$endif}     
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d, 32
  jl @LBB0_4
  sub rsp, 136
  vmovaps dqword ptr [rsp + 112], xmm13
  vmovaps dqword ptr [rsp + 96], xmm12
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovaps dqword ptr [rsp + 16], xmm7
  vmovaps dqword ptr [rsp], xmm6
  shr r8d, 5
  add rcx, 96
  lea rax, [r8 + 8*r8]
  lea rax, [r8 + 2*rax]
  xor r8d, r8d
  vmovss xmm0, dword ptr [rip + LCPI0_0]
  vmovss xmm1, dword ptr [rip + LCPI0_1]
  vmovdqu xmm2, dqword ptr [rip + LCPI0_2]
  vpbroadcastb ymm3, byte ptr [rip + LCPI0_6]
  vbroadcastss ymm4, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm5, dword ptr [rip + LCPI0_5]
@LBB0_2:
  movsx r9d, byte ptr [rdx + r8 + 18]
  vcvtsi2ss xmm6, xmm15, r9d
  vmulss xmm6, xmm6, xmm0
  vbroadcastss ymm7, xmm6
  vsubss xmm6, xmm1, xmm6
  vbroadcastss ymm6, xmm6
  vmovdqu xmm8, dqword ptr [rdx + r8]
  vpsrlw xmm9, xmm8, 4
  vpand xmm8, xmm8, xmm2
  vpand xmm9, xmm9, xmm2
  vpunpckhbw xmm10, xmm8, xmm9
  vpunpcklbw xmm8, xmm8, xmm9
  vinserti128 ymm8, ymm8, xmm10, 1
  vpaddb ymm8, ymm8, ymm3
  vextracti128 xmm9, ymm8, 1
  vpshufd xmm10, xmm8, 238
  vpmovsxbd ymm8, xmm8
  vcvtdq2ps ymm8, ymm8
  vpmovsxbd ymm10, xmm10
  vcvtdq2ps ymm10, ymm10
  vpmovsxbd ymm11, xmm9
  vcvtdq2ps ymm11, ymm11
  vmulps ymm8, ymm8, ymm4
  vmulps ymm10, ymm10, ymm4
  vmulps ymm11, ymm11, ymm4
  vandps ymm12, ymm8, ymm5
  vmulps ymm13, ymm8, ymm7
  vmulps ymm12, ymm13, ymm12
  vandps ymm13, ymm10, ymm5
  vfmadd231ps ymm12, ymm6, ymm8
  vmulps ymm8, ymm10, ymm7
  vmulps ymm8, ymm8, ymm13
  vandps ymm13, ymm11, ymm5
  vfmadd231ps ymm8, ymm6, ymm10
  vmulps ymm10, ymm11, ymm7
  vmulps ymm10, ymm10, ymm13
  vpshufd xmm9, xmm9, 238
  vpmovsxbd ymm9, xmm9
  vcvtdq2ps ymm9, ymm9
  vmulps ymm9, ymm9, ymm4
  vfmadd231ps ymm10, ymm6, ymm11
  vandps ymm11, ymm9, ymm5
  vmulps ymm7, ymm9, ymm7
  vmulps ymm7, ymm11, ymm7
  vfmadd231ps ymm7, ymm6, ymm9
  vpinsrw xmm6, xmm0, word ptr [rdx + r8 + 16], 0
  vcvtph2ps xmm6, xmm6
  vbroadcastss ymm6, xmm6
  vmulps ymm9, ymm12, ymm6
  vmulps ymm8, ymm8, ymm6
  vmulps ymm10, ymm10, ymm6
  vmulps ymm6, ymm7, ymm6
  vmovups yword ptr [rcx - 96], ymm9
  vmovups yword ptr [rcx - 64], ymm8
  vmovups yword ptr [rcx - 32], ymm10
  vmovups yword ptr [rcx], ymm6
  sub rcx, -128
  add r8, 19
  cmp rax, r8
  jne @LBB0_2
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  vmovaps xmm12, dqword ptr [rsp + 96]
  vmovaps xmm13, dqword ptr [rsp + 112]
  add rsp, 136
@LBB0_4:
  vzeroupper
end;
{$endif}

procedure PascalDequantizeQ43NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
      HalfGroupSize=GroupSize shr 1; // Half group size for quantization
      OneOver127=1.0/127.0;
var CountGroups,GroupIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloat;
    QGroup:PPasLLMUInt8Array;
    QValue:TPasLLMUInt8;
    QScale,QCurve:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize;
 for GroupIndex:=0 to CountGroups-1 do begin
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*(HalfGroupSize+3)]);
  QScale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@QGroup^[HalfGroupSize]))^);
  QCurve:=PPasLLMInt8(Pointer(@QGroup^[HalfGroupSize+2]))^*OneOver127;
  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[GroupIndex*GroupSize]);
  for Index:=0 to HalfGroupSize-1 do begin
   QValue:=QGroup^[Index];
   XGroup^:=DecodeQ43NLValueNibble(QValue and $f,QCurve)*QScale;
   inc(XGroup);
   XGroup^:=DecodeQ43NLValueNibble(QValue shr 4,QCurve)*QScale;
   inc(XGroup);
  end;
 end;
end;

{$ifdef cpuamd64}
procedure AMD64DequantizeQ80(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d, 31
  jle @L11
  vxorps xmm2, xmm2, xmm2
  sar r8d, 5
  xor r11d, r11d
  jmp @L6
@L8:
  vmovdqu ymm0, yword ptr [rdx]
  vbroadcastss ymm3, xmm3
  add r11, 1
  add rdx, 34
  vpmovsxbw ymm1, xmm0
  vextracti128 xmm0, ymm0, 1
  vpmovsxwd ymm4, xmm1
  vextracti128 xmm1, ymm1, 1
  vpmovsxbw ymm0, xmm0
  vpmovsxwd ymm1, xmm1
  vcvtdq2ps ymm4, ymm4
  vcvtdq2ps ymm1, ymm1
  vmulps ymm1, ymm1, ymm3
  vmulps ymm4, ymm4, ymm3
  vmovups yword ptr [r10+32], ymm1
  vpmovsxwd ymm1, xmm0
  vextracti128 xmm0, ymm0, 1
  vpmovsxwd ymm0, xmm0
  vcvtdq2ps ymm1, ymm1
  vmovups yword ptr [r10], ymm4
  vmulps ymm1, ymm1, ymm3
  vcvtdq2ps ymm0, ymm0
  vmulps ymm0, ymm0, ymm3
  vmovups yword ptr [r10+64], ymm1
  vmovups yword ptr [r10+96], ymm0
  cmp r8d, r11d
  jle @L13
@L6:
  vpxor xmm5, xmm5, xmm5
  vpinsrw xmm3, xmm5, word ptr [rdx+32], 0
  lea rax, [rdx+32]
  mov r10, rcx
  sub rcx, -128
  vcvtph2ps xmm3, xmm3
  vmovaps xmm1, xmm3
  cmp r10, rax
  jnb @L8
  cmp rdx, rcx
  jnb @L8
  xor eax, eax
@L3:
  movsx r9d, byte ptr [rdx+rax]
  vcvtsi2ss xmm0, xmm2, r9d
  vmulss xmm0, xmm0, xmm1
  vmovss dword ptr [r10+rax*4], xmm0
  add rax, 1
  cmp rax, 32
  jne @L3
  add r11, 1
  add rdx, 34
  cmp r8d, r11d
  jg @L6
@L13:
  vzeroupper
@L11:
end;
{$endif}

procedure PascalDequantizeQ80(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
var CountGroups,GroupIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloatArray;
    QGroup:PPasLLMInt8Array;
    Scale:TPasLLMFloat;
begin
 CountGroups:=Count div GroupSize;
 for GroupIndex:=0 to CountGroups-1 do begin
  QGroup:=Pointer(@PPasLLMInt8Array(aQ)^[GroupIndex*(GroupSize+2)]);
  Scale:=ConvertFloat16ToFloat32(PPasLLMUInt16(Pointer(@QGroup^[GroupSize]))^);
  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[GroupIndex*GroupSize]);
  for Index:=0 to GroupSize-1 do begin
   XGroup^[Index]:=QGroup^[Index]*Scale;
  end;
 end;
end;

{$ifdef cpuamd64}
// Needs AVX2 and F16C
procedure AMD64DequantizeF8E5M2(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB0_17
  mov eax, r8d
  cmp r8d, 3
  jbe @LBB0_2
  lea r9, [rcx + 4*rax]
  lea r10, [rdx + rax]
  cmp rcx, r10
  setb r10b
  cmp rdx, r9
  setb r9b
  test r10b, r9b
  je @LBB0_8
@LBB0_2:
  xor r8d, r8d
@LBB0_3:
  mov r9, r8
  test al, 1
  je @LBB0_5
  movzx r9d, byte ptr [rdx + r8]
  vmovd xmm0, r9d
  vpslld xmm0, xmm0, 8
  vcvtph2ps xmm0, xmm0
  vmovd dword ptr [rcx + 4*r8], xmm0
  mov r9, r8
  or r9, 1
@LBB0_5:
  lea r10, [rax - 1]
  cmp r8, r10
  je @LBB0_17
@LBB0_6:
  movzx r8d, byte ptr [rdx + r9]
  vmovd xmm0, r8d
  vpslld xmm0, xmm0, 8
  vcvtph2ps xmm0, xmm0
  vmovss dword ptr [rcx + 4*r9], xmm0
  movzx r8d, byte ptr [rdx + r9 + 1]
  vmovd xmm0, r8d
  vpslld xmm0, xmm0, 8
  vcvtph2ps xmm0, xmm0
  vmovd dword ptr [rcx + 4*r9 + 4], xmm0
  add r9, 2
  cmp rax, r9
  jne @LBB0_6
@LBB0_17:
  vzeroupper
  jmp @Exit
@LBB0_8:
  cmp r8d, 32
  jae @LBB0_10
  xor r8d, r8d
  jmp @LBB0_14
@LBB0_10:
  mov r8d, eax
  and r8d, 2147483616
  xor r9d, r9d
@LBB0_11:
  vpmovzxbw xmm0, qword ptr [rdx + r9]
  vpmovzxbw xmm1, qword ptr [rdx + r9 + 8]
  vpmovzxbw xmm2, qword ptr [rdx + r9 + 16]
  vpmovzxbw xmm3, qword ptr [rdx + r9 + 24]
  vpsllw xmm0, xmm0, 8
  vpsllw xmm1, xmm1, 8
  vpsllw xmm2, xmm2, 8
  vpsllw xmm3, xmm3, 8
  vcvtph2ps ymm0, xmm0
  vcvtph2ps ymm1, xmm1
  vcvtph2ps ymm2, xmm2
  vcvtph2ps ymm3, xmm3
  vmovdqu yword ptr [rcx + 4*r9], ymm0
  vmovups yword ptr [rcx + 4*r9 + 32], ymm1
  vmovups yword ptr [rcx + 4*r9 + 64], ymm2
  vmovups yword ptr [rcx + 4*r9 + 96], ymm3
  add r9, 32
  cmp r8, r9
  jne @LBB0_11
  cmp r8d, eax
  je @LBB0_17
  test al, 28
  je @LBB0_3
@LBB0_14:
  mov r9, r8
  mov r8d, eax
  and r8d, 2147483644
  vpxor xmm0, xmm0, xmm0
@LBB0_15:
  vmovd xmm1, dword ptr [rdx + r9]
  vpunpcklbw xmm1, xmm0, xmm1
  vcvtph2ps xmm1, xmm1
  vmovups dqword ptr [rcx + 4*r9], xmm1
  add r9, 4
  cmp r8, r9
  jne @LBB0_15
  cmp r8d, eax
  jne @LBB0_3
  jmp @LBB0_17
@Exit:
end;
{$endif}

procedure PascalDequantizeF8E5M2(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  PPasLLMFloatArray(aX)^[Index]:=FP8E5M2ToFloat32Table[PPasLLMUInt8Array(aQ)^[Index]];
 end;
end; 

{$ifdef cpuamd64}
// Needs AVX2
procedure AMD64DequantizeBF16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB0_13
  mov eax, r8d
  cmp r8d, 3
  ja @LBB0_3
  xor r8d, r8d
  jmp @LBB0_12
@LBB0_3:
  cmp r8d, 32
  jae @LBB0_5
  xor r8d, r8d
  jmp @LBB0_9
@LBB0_5:
  mov r8d, eax
  and r8d, 2147483616
  lea r9d, [rax + rax]
  and r9d, -64
  xor r10d, r10d
@LBB0_6:
  vpmovzxwd ymm0, dqword ptr [rdx + r10]
  vpmovzxwd ymm1, dqword ptr [rdx + r10 + 16]
  vpmovzxwd ymm2, dqword ptr [rdx + r10 + 32]
  vpmovzxwd ymm3, dqword ptr [rdx + r10 + 48]
  vpslld ymm0, ymm0, 16
  vpslld ymm1, ymm1, 16
  vpslld ymm2, ymm2, 16
  vpslld ymm3, ymm3, 16
  vmovdqu yword ptr [rcx + 2*r10], ymm0
  vmovdqu yword ptr [rcx + 2*r10 + 32], ymm1
  vmovdqu yword ptr [rcx + 2*r10 + 64], ymm2
  vmovdqu yword ptr [rcx + 2*r10 + 96], ymm3
  add r10, 64
  cmp r9, r10
  jne @LBB0_6
  cmp r8d, eax
  je @LBB0_13
  test al, 28
  je @LBB0_12
@LBB0_9:
  mov r9, r8
  mov r8d, eax
  and r8d, 2147483644
@LBB0_10:
  vpmovzxwd xmm0, qword ptr [rdx + 2*r9]
  vpslld xmm0, xmm0, 16
  vmovdqu dqword ptr [rcx + 4*r9], xmm0
  add r9, 4
  cmp r8, r9
  jne @LBB0_10
  cmp r8d, eax
  je @LBB0_13
@LBB0_12:
  movzx r9d, word ptr [rdx + 2*r8]
  shl r9d, 16
  mov dword ptr [rcx + 4*r8], r9d
  inc r8
  cmp rax, r8
  jne @LBB0_12
@LBB0_13:
  vzeroupper
end;
{$endif}

procedure PascalDequantizeBF16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  PPasLLMFloatArray(aX)^[Index]:=ConvertBFloat16ToFloat32(PPasLLMUInt16Array(aQ)^[Index]);
 end;
end;

{$ifdef cpuamd64}
// Needs AVX2 and F16C
procedure AMD64DequantizeF16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB0_13
  mov eax, r8d
  cmp r8d, 3
  ja @LBB0_3
  xor r8d, r8d
  jmp @LBB0_12
@LBB0_3:
  cmp r8d, 32
  jae @LBB0_5
  xor r8d, r8d
  jmp @LBB0_9
@LBB0_5:
  mov r8d, eax
  and r8d, 2147483616
  lea r9d, [rax + rax]
  and r9d, -64
  xor r10d, r10d
@LBB0_6:
  vcvtph2ps ymm0, dqword ptr [rdx + r10]
  vcvtph2ps ymm1, dqword ptr [rdx + r10 + 16]
  vcvtph2ps ymm2, dqword ptr [rdx + r10 + 32]
  vcvtph2ps ymm3, dqword ptr [rdx + r10 + 48]
  vmovdqu yword ptr [rcx + 2*r10], ymm0
  vmovups yword ptr [rcx + 2*r10 + 32], ymm1
  vmovups yword ptr [rcx + 2*r10 + 64], ymm2
  vmovups yword ptr [rcx + 2*r10 + 96], ymm3
  add r10, 64
  cmp r9, r10
  jne @LBB0_6
  cmp r8d, eax
  je @LBB0_13
  test al, 28
  je @LBB0_12
@LBB0_9:
  mov r9, r8
  mov r8d, eax
  and r8d, 2147483644
@LBB0_10:
  vcvtph2ps xmm0, qword ptr [rdx + 2*r9]
  vmovdqu dqword ptr [rcx + 4*r9], xmm0
  add r9, 4
  cmp r8, r9
  jne @LBB0_10
  cmp r8d, eax
  je @LBB0_13
@LBB0_12:
  vpinsrw xmm0, xmm0, word ptr [rdx + 2*r8], 0
  vcvtph2ps xmm0, xmm0
  vmovd dword ptr [rcx + 4*r8], xmm0
  inc r8
  cmp rax, r8
  jne @LBB0_12
@LBB0_13:
  vzeroupper
end;
{$endif}

procedure PascalDequantizeF16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  PPasLLMFloatArray(aX)^[Index]:=ConvertFloat16ToFloat32(PPasLLMUInt16Array(aQ)^[Index]);
 end;
end;

procedure TPasLLMTensor.Dequantize(const aX:PPasLLMFloatArray;const aCount:TPasLLMSizeInt);
begin
 case fDataType of
  TPasLLMTensorDataType.Q40:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    AMD64DequantizeQ40(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeQ40(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q40NL:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    AMD64DequantizeQ40NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeQ40NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q41NL:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    AMD64DequantizeQ41NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeQ41NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q42NL:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    AMD64DequantizeQ42NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeQ42NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q43NL:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    AMD64DequantizeQ43NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeQ43NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q80:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    AMD64DequantizeQ80(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeQ80(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q3F8:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
    AMD64DequantizeQ3F8(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeQ3F8(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q6F16:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
//  AMD64DequantizeQ7F8(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
    PascalDequantizeQ6F16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeQ6F16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q7F8:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
//  AMD64DequantizeQ7F8(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
    PascalDequantizeQ7F8(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeQ7F8(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.F8_E4M3:begin
   PascalDequantizeF8E4M3(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
  end;
  TPasLLMTensorDataType.F8_E5M2:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
    AMD64DequantizeF8E5M2(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeF8E5M2(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;   
  TPasLLMTensorDataType.BF16:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    AMD64DequantizeBF16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt16Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeBF16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt16Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.F16:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
    AMD64DequantizeF16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt16Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalDequantizeF16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt16Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.F32:begin
   Move(fValues^,aX^[0],aCount*SizeOf(TPasLLMFloat));
  end;
  else begin
  end;
 end;
end;

{$ifdef cpuamd64}
// Needs AVX2 and F16C
procedure AMD64QuantizeQ3F8(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
     TAlign4xUInt32=record
      Values:array[0..3] of TPasLLMUInt32;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      LCPI0_2:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_3:TPasLLMUInt32=TPasLLMUInt32($3727c5ac);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($40800000);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($40e00000);
      LCPI0_6:TPasLLMUInt32=TPasLLMUInt32($80000000);
      LCPI0_7:TPasLLMUInt32=TPasLLMUInt32($3effffff);
      LCPI0_8:TPasLLMUInt32=TPasLLMUInt32($4f000000);
      LCPI0_9:TPasLLMUInt32=TPasLLMUInt32(1792);
      LCPI0_10:TPasLLMUInt32=TPasLLMUInt32(14336);
      LCPI0_11:TPasLLMUInt32=TPasLLMUInt32(114688);
      LCPI0_12:TPasLLMUInt32=TPasLLMUInt32(917504);
      LCPI0_13:TPasLLMUInt32=TPasLLMUInt32(7340032);
      LCPI0_14:TPasLLMUInt32=TPasLLMUInt32(58720256);
      LCPI0_15:TPasLLMUInt32=TPasLLMUInt32(469762048);
      LCPI0_1:TAlign16xUInt8=(Values:(0,255,0,255,0,255,0,255,0,255,0,255,0,255,0,255));
      LCPI0_16:TAlign4xUInt32=(Values:(8,11,14,17));
      LCPI0_17:TAlign4xUInt32=(Values:(1792,14336,114688,917504));
      LCPI0_18:TAlign4xUInt32=(Values:(20,26,0,0));
      LCPI0_19:TAlign4xUInt32=(Values:(7340032,469762048,0,0));
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  push rsi
  push rdi
  sub rsp, 744
  vmovaps dqword ptr [rsp + 720], xmm15
  vmovaps dqword ptr [rsp + 704], xmm14
  vmovaps dqword ptr [rsp + 688], xmm13
  vmovdqa dqword ptr [rsp + 672], xmm12
  vmovaps dqword ptr [rsp + 656], xmm11
  vmovdqa dqword ptr [rsp + 640], xmm10
  vmovaps dqword ptr [rsp + 624], xmm9
  vmovdqa dqword ptr [rsp + 608], xmm8
  vmovdqa dqword ptr [rsp + 592], xmm7
  vmovdqa dqword ptr [rsp + 576], xmm6
  xor eax, eax
  mov r9d, 0
  cmp r8d, 8
  jl @LBB0_10
  lea r9d, [r8 - 8]
  mov eax, r9d
  shr eax, 3
  inc eax
  cmp r9d, 56
  jae @LBB0_3
  xor r10d, r10d
  xor r9d, r9d
  jmp @LBB0_6
@LBB0_3:
  mov r10d, eax
  and r10d, -8
  lea r9, [8*r10]
  vbroadcastss ymm0, dword ptr [rip + LCPI0_0]
  vmovups yword ptr [rsp + 416], ymm0
  xor r11d, r11d
  vbroadcastss ymm0, dword ptr [rip + LCPI0_6]
  vmovups yword ptr [rsp + 384], ymm0
  vbroadcastss ymm0, dword ptr [rip + LCPI0_7]
  vmovups yword ptr [rsp + 352], ymm0
  vbroadcastss ymm0, dword ptr [rip + LCPI0_9]
  vmovups yword ptr [rsp + 320], ymm0
  vbroadcastss ymm0, dword ptr [rip + LCPI0_10]
  vmovups yword ptr [rsp + 288], ymm0
  vbroadcastss ymm0, dword ptr [rip + LCPI0_11]
  vmovups yword ptr [rsp + 256], ymm0
  vbroadcastss ymm0, dword ptr [rip + LCPI0_12]
  vmovups yword ptr [rsp + 224], ymm0
  vbroadcastss ymm0, dword ptr [rip + LCPI0_13]
  vmovups yword ptr [rsp + 192], ymm0
  vbroadcastss ymm0, dword ptr [rip + LCPI0_14]
  vmovups yword ptr [rsp + 160], ymm0
  mov rsi, rcx
  vbroadcastss ymm0, dword ptr [rip + LCPI0_15]
  vmovups yword ptr [rsp + 128], ymm0
@LBB0_4:
  vmovups ymm0, yword ptr [rsi + 96]
  vmovups yword ptr [rsp + 32], ymm0
  vmovups xmm8, dqword ptr [rsi + 160]
  vmovups xmm12, dqword ptr [rsi + 128]
  vmovups xmm1, dqword ptr [rsi + 192]
  vmovups xmm4, dqword ptr [rsi + 224]
  vunpcklps xmm0, xmm12, xmm8
  vmovups xmm11, dqword ptr [rsi]
  vmovups xmm13, dqword ptr [rsi + 32]
  vmovups xmm14, dqword ptr [rsi + 64]
  vinsertf128 ymm3, ymm0, xmm0, 1
  vmovups xmm0, dqword ptr [rsi + 96]
  vmovlhps xmm5, xmm0, xmm14
  vunpcklps xmm6, xmm11, xmm13
  vshufps xmm2, xmm6, xmm5, 36
  vmovups yword ptr [rsp], ymm2
  vunpcklps xmm6, xmm1, xmm4
  vinsertf128 ymm6, ymm0, xmm6, 1
  vinsertps xmm7, xmm8, xmm12, 76
  vinsertf128 ymm7, ymm0, xmm7, 1
  vunpcklps xmm9, xmm14, xmm0
  vinsertps xmm10, xmm13, xmm11, 76
  vblendps xmm10, xmm9, xmm10, 3
  vblendps ymm6, ymm7, ymm6, 192
  vinsertps xmm7, xmm1, xmm4, 179
  vinsertps xmm9, xmm14, xmm0, 179
  vunpckhps xmm15, xmm11, xmm13
  vinsertf128 ymm7, ymm0, xmm7, 1
  vblendps xmm2, xmm9, xmm15, 3
  vunpckhps xmm9, xmm12, xmm8
  vinsertf128 ymm9, ymm0, xmm9, 1
  vblendps ymm7, ymm9, ymm7, 192
  vmovlhps xmm9, xmm4, xmm1
  vshufps xmm9, xmm9, xmm9, 36
  vinsertf128 ymm9, ymm0, xmm9, 1
  vblendps ymm3, ymm3, ymm9, 192
  vmovups yword ptr [rsp + 96], ymm3
  vmovups ymm5, yword ptr [rsi + 64]
  vunpckhps xmm1, xmm1, xmm4
  vmovups ymm9, yword ptr [rsi + 32]
  vblendps ymm3, ymm6, ymm10, 15
  vmovups yword ptr [rsp + 64], ymm3
  vmovups ymm10, yword ptr [rsi]
  vshufps xmm6, xmm8, xmm12, 51
  vmovups ymm15, yword ptr [rsi + 160]
  vblendps ymm2, ymm7, ymm2, 15
  vmovups yword ptr [rsp + 480], ymm2
  vmovups ymm4, yword ptr [rsi + 128]
  vinsertf128 ymm1, ymm0, xmm1, 1
  vshufps xmm2, xmm6, xmm6, 226
  vinsertf128 ymm2, ymm0, xmm2, 1
  vblendps ymm8, ymm2, ymm1, 192
  vmovups ymm7, yword ptr [rsi + 192]
  vunpckhps xmm1, xmm14, xmm0
  vmovups ymm3, yword ptr [rsi + 224]
  vshufps xmm2, xmm13, xmm11, 51
  vshufps xmm6, xmm2, xmm1, 226
  vunpcklpd ymm1, ymm3, ymm7
  vunpcklps ymm2, ymm4, ymm15
  vshufps ymm13, ymm2, ymm1, 36
  vunpcklps ymm1, ymm10, ymm9
  vextractf128 xmm1, ymm1, 1
  vmovups ymm0, yword ptr [rsp + 96]
  vblendps ymm0, ymm0, yword ptr [rsp], 15
  vmovups yword ptr [rsp + 448], ymm0
  vmovups ymm11, yword ptr [rsp + 32]
  vmovaps ymm0, ymm5
  vunpcklps ymm2, ymm5, ymm11
  vpermpd ymm2, ymm2, 170
  vblendps xmm1, xmm2, xmm1, 3
  vunpcklps ymm2, ymm7, ymm3
  vshufps ymm5, ymm15, ymm4, 17
  vshufps ymm14, ymm5, ymm2, 226
  vunpckhpd ymm2, ymm3, ymm7
  vunpckhps ymm5, ymm4, ymm15
  vshufps ymm2, ymm5, ymm2, 36
  vunpckhps ymm5, ymm10, ymm9
  vextractf128 xmm5, ymm5, 1
  vunpckhps ymm12, ymm0, ymm11
  vpermpd ymm12, ymm12, 170
  vblendps xmm12, xmm12, xmm5, 3
  vunpckhps ymm3, ymm7, ymm3
  vblendps ymm5, ymm8, ymm6, 15
  vshufps ymm6, ymm15, ymm4, 51
  vshufps ymm4, ymm9, ymm10, 17
  vextractf128 xmm7, ymm4, 1
  vblendps ymm13, ymm13, ymm1, 15
  vshufps ymm1, ymm11, ymm0, 17
  vmovaps ymm8, ymm0
  vshufps ymm1, ymm1, ymm1, 226
  vpermpd ymm1, ymm1, 170
  vshufps xmm1, xmm7, xmm1, 226
  vshufps ymm0, ymm6, ymm3, 226
  vshufps ymm6, ymm9, ymm10, 51
  vextractf128 xmm6, ymm6, 1
  vblendps ymm4, ymm2, ymm12, 15
  vmovups yword ptr [rsp + 544], ymm4
  vshufps ymm2, ymm11, ymm8, 51
  vshufps ymm2, ymm2, ymm2, 226
  vpermpd ymm2, ymm2, 170
  vblendps ymm9, ymm14, ymm1, 15
  vmovups yword ptr [rsp + 512], ymm9
  vshufps xmm1, xmm6, xmm2, 226
  vmovups ymm7, yword ptr [rsp + 416]
  vmovups ymm12, yword ptr [rsp + 64]
  vandps ymm2, ymm12, ymm7
  vmovups ymm14, yword ptr [rsp + 480]
  vandps ymm3, ymm14, ymm7
  vmovups ymm8, yword ptr [rsp + 448]
  vandps ymm6, ymm8, ymm7
  vmaxps ymm2, ymm2, ymm3
  vandps ymm3, ymm5, ymm7
  vmaxps ymm3, ymm6, ymm3
  vandps ymm6, ymm13, ymm7
  vmaxps ymm2, ymm2, ymm6
  vandps ymm6, ymm9, ymm7
  vmaxps ymm3, ymm3, ymm6
  vblendps ymm1, ymm0, ymm1, 15
  vmovups yword ptr [rsp + 96], ymm1
  vandps ymm0, ymm4, ymm7
  vmaxps ymm0, ymm2, ymm0
  vandps ymm1, ymm1, ymm7
  vmaxps ymm1, ymm3, ymm1
  vmaxps ymm0, ymm1, ymm0
{$ifdef fpc}
  vcvtps2ph xmm0, ymm0, 4
{$else}
  db $c4,$e3,$7d,$1d,$c0,$04
{$endif}
  vmovaps dqword ptr [rsp], xmm0
  vandps xmm0, xmm0, dqword ptr [rip + LCPI0_1]
  vcvtph2ps ymm1, xmm0
  vmovups yword ptr [rsp + 32], ymm1
  vrcpps ymm0, ymm1
  vmulps ymm1, ymm1, ymm0
  vbroadcastss ymm6, dword ptr [rip + LCPI0_2]
  vsubps ymm1, ymm6, ymm1
  vmulps ymm1, ymm0, ymm1
  vaddps ymm11, ymm0, ymm1
  vbroadcastss ymm15, dword ptr [rip + LCPI0_4]
  vmulps ymm0, ymm8, ymm15
  vmulps ymm0, ymm11, ymm0
  vsubps ymm0, ymm15, ymm0
  vxorps xmm1, xmm1, xmm1
  vmaxps ymm0, ymm0, ymm1
  vxorps xmm4, xmm4, xmm4
  vbroadcastss ymm10, dword ptr [rip + LCPI0_5]
  vminps ymm0, ymm10, ymm0
  vmovups ymm2, yword ptr [rsp + 384]
  vandps ymm1, ymm0, ymm2
  vmovups ymm3, yword ptr [rsp + 352]
  vorps ymm1, ymm1, ymm3
  vaddps ymm0, ymm0, ymm1
  vroundps ymm0, ymm0, 11
  vmulps ymm6, ymm12, ymm15
  vcvttps2dq ymm1, ymm0
  vmulps ymm6, ymm11, ymm6
  vsubps ymm6, ymm15, ymm6
  vmaxps ymm6, ymm6, ymm4
  vbroadcastss ymm9, dword ptr [rip + LCPI0_8]
  vsubps ymm0, ymm0, ymm9
  vminps ymm6, ymm10, ymm6
  vandps ymm7, ymm6, ymm2
  vorps ymm7, ymm7, ymm3
  vpsrad ymm12, ymm1, 31
  vaddps ymm6, ymm6, ymm7
  vroundps ymm6, ymm6, 11
  vcvttps2dq ymm8, ymm6
  vcvttps2dq ymm0, ymm0
  vpsrad ymm7, ymm8, 31
  vsubps ymm6, ymm6, ymm9
  vmulps ymm14, ymm14, ymm15
  vcvttps2dq ymm6, ymm6
  vmulps ymm14, ymm14, ymm11
  vsubps ymm14, ymm15, ymm14
  vmaxps ymm14, ymm14, ymm4
  vpand ymm12, ymm12, ymm0
  vminps ymm0, ymm14, ymm10
  vandps ymm14, ymm0, ymm2
  vorps ymm14, ymm14, ymm3
  vpand ymm6, ymm6, ymm7
  vaddps ymm0, ymm14, ymm0
  vroundps ymm7, ymm0, 11
  vcvttps2dq ymm0, ymm7
  vpsrad ymm14, ymm0, 31
  vsubps ymm7, ymm7, ymm9
  vmulps ymm5, ymm15, ymm5
  vmulps ymm5, ymm11, ymm5
  vcvttps2dq ymm7, ymm7
  vsubps ymm5, ymm15, ymm5
  vmaxps ymm5, ymm5, ymm4
  vminps ymm5, ymm10, ymm5
  vpand ymm7, ymm14, ymm7
  vandps ymm14, ymm5, ymm2
  vorps ymm14, ymm14, ymm3
  vaddps ymm5, ymm14, ymm5
  vpor ymm1, ymm12, ymm1
  vmovdqu yword ptr [rsp + 64], ymm1
  vroundps ymm12, ymm5, 11
  vcvttps2dq ymm5, ymm12
  vsubps ymm12, ymm12, ymm9
  vpsrad ymm14, ymm5, 31
  vcvttps2dq ymm12, ymm12
  vpand ymm12, ymm12, ymm14
  vmulps ymm4, ymm13, ymm15
  vmulps ymm4, ymm11, ymm4
  vsubps ymm4, ymm15, ymm4
  vpxor xmm1, xmm1, xmm1
  vmaxps ymm4, ymm4, ymm1
  vminps ymm4, ymm10, ymm4
  vpor ymm6, ymm8, ymm6
  vandps ymm8, ymm4, ymm2
  vorps ymm8, ymm8, ymm3
  vaddps ymm4, ymm8, ymm4
  vpor ymm0, ymm0, ymm7
  vroundps ymm4, ymm4, 11
  vcvttps2dq ymm7, ymm4
  vsubps ymm4, ymm4, ymm9
  vpsrad ymm8, ymm7, 31
  vcvttps2dq ymm4, ymm4
  vpand ymm8, ymm8, ymm4
  vmulps ymm4, ymm15, yword ptr [rsp + 512]
  vmulps ymm4, ymm11, ymm4
  vsubps ymm4, ymm15, ymm4
  vmaxps ymm4, ymm4, ymm1
  vminps ymm13, ymm10, ymm4
  vmovaps ymm14, ymm10
  vpor ymm4, ymm12, ymm5
  vandps ymm5, ymm13, ymm2
  vorps ymm5, ymm5, ymm3
  vaddps ymm12, ymm13, ymm5
  vpor ymm5, ymm8, ymm7
  vroundps ymm7, ymm12, 11
  vcvttps2dq ymm8, ymm7
  vsubps ymm7, ymm7, ymm9
  vpsrad ymm12, ymm8, 31
  vcvttps2dq ymm7, ymm7
  vpand ymm7, ymm12, ymm7
  vpslld ymm6, ymm6, 11
  vpslld ymm0, ymm0, 14
  vpor ymm7, ymm8, ymm7
  vmulps ymm8, ymm15, yword ptr [rsp + 544]
  vmulps ymm8, ymm8, ymm11
  vpand ymm6, ymm6, yword ptr [rsp + 288]
  vsubps ymm8, ymm15, ymm8
  vmaxps ymm8, ymm8, ymm1
  vminps ymm8, ymm8, ymm10
  vpand ymm0, ymm0, yword ptr [rsp + 256]
  vandps ymm10, ymm8, ymm2
  vorps ymm10, ymm10, ymm3
  vaddps ymm8, ymm8, ymm10
  vpor ymm0, ymm6, ymm0
  vroundps ymm6, ymm8, 11
  vcvttps2dq ymm8, ymm6
  vsubps ymm6, ymm6, ymm9
  vpsrad ymm10, ymm8, 31
  vcvttps2dq ymm6, ymm6
  vpand ymm6, ymm10, ymm6
  vpor ymm6, ymm8, ymm6
  vmulps ymm8, ymm15, yword ptr [rsp + 96]
  vmulps ymm8, ymm8, ymm11
  vpslld ymm4, ymm4, 17
  vpslld ymm5, ymm5, 20
  vpand ymm4, ymm4, yword ptr [rsp + 224]
  vpand ymm5, ymm5, yword ptr [rsp + 192]
  vpslld ymm7, ymm7, 23
  vsubps ymm8, ymm15, ymm8
  vpor ymm4, ymm4, ymm5
  vmaxps ymm5, ymm8, ymm1
  vminps ymm5, ymm14, ymm5
  vandps ymm8, ymm5, ymm2
  vpand ymm7, ymm7, yword ptr [rsp + 160]
  vorps ymm8, ymm8, ymm3
  vaddps ymm5, ymm8, ymm5
  vroundps ymm5, ymm5, 11
  vpor ymm4, ymm4, ymm7
  vcvttps2dq ymm7, ymm5
  vsubps ymm5, ymm5, ymm9
  vcvttps2dq ymm5, ymm5
  vpsrad ymm8, ymm7, 31
  vpand ymm5, ymm8, ymm5
  vpor ymm5, ymm7, ymm5
  vmovdqa xmm2, dqword ptr [rsp]
  vpsrlw xmm3, xmm2, 8
  vpmovzxwd ymm3, xmm3
  vpslld ymm5, ymm5, 29
  vpor ymm3, ymm5, ymm3
  vmovdqu ymm1, yword ptr [rsp + 64]
  vpslld ymm1, ymm1, 8
  vpand ymm1, ymm1, yword ptr [rsp + 320]
  vpor ymm1, ymm3, ymm1
  vpor ymm0, ymm1, ymm0
  vpor ymm0, ymm0, ymm4
  vpslld ymm1, ymm6, 26
  vpand ymm1, ymm1, yword ptr [rsp + 128]
  vpor ymm0, ymm0, ymm1
  vbroadcastss ymm1, dword ptr [rip + LCPI0_3]
  vcmpleps ymm1, ymm1, yword ptr [rsp + 32]
  vandps ymm0, ymm1, ymm0
  vmovups yword ptr [rdx + 4*r11], ymm0
  add r11, 8
  add rsi, 256
  cmp r10, r11
  jne @LBB0_4
  cmp r10d, eax
  jne @LBB0_6
@LBB0_10:
  cmp r9d, r8d
  jge @LBB0_26
  mov r10d, r9d
  or r10d, 1
  vpxor xmm3, xmm3, xmm3
  vpxor xmm4, xmm4, xmm4
  cmp r10d, r8d
  jge @LBB0_13
  mov r10d, r10d
  vmovd xmm4, dword ptr [rcx + 4*r10]
@LBB0_13:
  mov r10d, r9d
  or r10d, 2
  cmp r10d, r8d
  jge @LBB0_15
  mov r10d, r10d
  vmovd xmm3, dword ptr [rcx + 4*r10]
@LBB0_15:
  mov r10d, r9d
  or r10d, 3
  vxorps xmm0, xmm0, xmm0
  vxorps xmm5, xmm5, xmm5
  cmp r10d, r8d
  jge @LBB0_17
  mov r10d, r10d
  vmovss xmm5, dword ptr [rcx + 4*r10]
@LBB0_17:
  mov r10d, r9d
  mov r11d, r9d
  or r11d, 4
  cmp r11d, r8d
  jge @LBB0_19
  mov r11d, r11d
  vmovss xmm0, dword ptr [rcx + 4*r11]
@LBB0_19:
  mov r11d, r9d
  or r11d, 5
  vxorps xmm2, xmm2, xmm2
  vxorps xmm1, xmm1, xmm1
  cmp r11d, r8d
  jge @LBB0_21
  mov r11d, r11d
  vmovss xmm1, dword ptr [rcx + 4*r11]
@LBB0_21:
  vmovss xmm6, dword ptr [rcx + 4*r10]
  or r9d, 6
  cmp r9d, r8d
  jge @LBB0_23
  mov r9d, r9d
  vmovss xmm2, dword ptr [rcx + 4*r9]
@LBB0_23:
  vinsertps xmm4, xmm6, xmm4, 16
  vinsertps xmm3, xmm4, xmm3, 32
  vinsertps xmm6, xmm3, xmm5, 48
  vbroadcastss xmm3, dword ptr [rip + LCPI0_0]
  vandps xmm4, xmm6, xmm3
  vandps xmm5, xmm0, xmm3
  vandps xmm7, xmm1, xmm3
  vandps xmm8, xmm2, xmm3
  vshufps xmm9, xmm4, xmm4, 78
  vmaxps xmm4, xmm9, xmm4
  vmovshdup xmm9, xmm4
  vmaxss xmm5, xmm4, xmm5
  vmaxss xmm4, xmm8, xmm7
  vmaxss xmm7, xmm9, xmm4
  vxorps xmm4, xmm4, xmm4
  vmaxss xmm5, xmm5, xmm4
  vmaxss xmm5, xmm5, xmm7
{$ifdef fpc}
  vcvtps2ph xmm5, xmm5, 4
{$else}
  db $c4,$e3,$79,$1d,$ed,$04
{$endif}
  vpextrw ecx, xmm5, 0
  mov r9d, ecx
  and r9d, 65280
  vmovd xmm5, r9d
  vcvtph2ps xmm7, xmm5
  xor r9d, r9d
  vucomiss xmm7, dword ptr [rip + LCPI0_3]
  jb @LBB0_25
  movzx ecx, cx
  vbroadcastss xmm5, dword ptr [rip + LCPI0_4]
  vmulps xmm8, xmm6, xmm5
  vmovss xmm6, dword ptr [rip + LCPI0_2]
  vdivss xmm12, xmm6, xmm7
  vbroadcastss xmm6, xmm12
  vmulps xmm7, xmm8, xmm6
  vsubps xmm8, xmm5, xmm7
  vxorps xmm7, xmm7, xmm7
  vmaxps xmm10, xmm8, xmm7
  vbroadcastss xmm8, dword ptr [rip + LCPI0_5]
  vbroadcastss xmm9, dword ptr [rip + LCPI0_6]
  vminps xmm11, xmm10, xmm8
  vandps xmm13, xmm11, xmm9
  vbroadcastss xmm10, dword ptr [rip + LCPI0_7]
  vorps xmm13, xmm13, xmm10
  vaddps xmm11, xmm11, xmm13
  vroundps xmm13, xmm11, 11
  vcvttps2dq xmm14, xmm13
  vpsrad xmm15, xmm14, 31
  vbroadcastss xmm11, dword ptr [rip + LCPI0_8]
  vsubps xmm13, xmm13, xmm11
  vcvttps2dq xmm13, xmm13
  vpand xmm13, xmm13, xmm15
  vpor xmm13, xmm14, xmm13
  vpsllvd xmm13, xmm13, dqword ptr [rip + LCPI0_16]
  shr ecx, 8
  vpand xmm13, xmm13, dqword ptr [rip + LCPI0_17]
  vinsertps xmm0, xmm0, xmm2, 16
  vmulps xmm0, xmm0, xmm5
  vmovss xmm2, dword ptr [rip + LCPI0_4]
  vmulss xmm1, xmm1, xmm2
  vmulss xmm1, xmm12, xmm1
  vsubss xmm1, xmm2, xmm1
  vmaxss xmm1, xmm1, xmm4
  vminss xmm1, xmm1, dword ptr [rip + LCPI0_5]
  vandnps xmm2, xmm3, xmm1
  vmovss xmm4, dword ptr [rip + LCPI0_7]
  vandps xmm3, xmm4, xmm3
  vorps xmm2, xmm3, xmm2
  vaddss xmm1, xmm1, xmm2
  vroundss xmm1, xmm1, xmm1, 11
  vcvttss2si r9, xmm1
  and r9d, 7
  shl r9d, 23
  vpshufd xmm1, xmm13, 238
  vpor xmm1, xmm13, xmm1
  vpshufd xmm2, xmm1, 85
  vpor xmm1, xmm1, xmm2
  vmulps xmm0, xmm0, xmm6
  vsubps xmm0, xmm5, xmm0
  vmaxps xmm0, xmm0, xmm7
  vminps xmm0, xmm8, xmm0
  vandps xmm2, xmm9, xmm0
  vorps xmm2, xmm10, xmm2
  vaddps xmm0, xmm0, xmm2
  vroundps xmm0, xmm0, 11
  vcvttps2dq xmm2, xmm0
  vpsrad xmm3, xmm2, 31
  vsubps xmm0, xmm0, xmm11
  vcvttps2dq xmm0, xmm0
  vpand xmm0, xmm0, xmm3
  vpor xmm0, xmm2, xmm0
  vpsllvd xmm0, xmm0, dqword ptr [rip + LCPI0_18]
  vpand xmm0, xmm0, dqword ptr [rip + LCPI0_19]
  vpinsrd xmm1, xmm1, r9d, 1
  vpor xmm0, xmm1, xmm0
  vpshufd xmm1, xmm0, 85
  vpor xmm0, xmm0, xmm1
  vmovd r9d, xmm0
  or r9d, ecx
  or r9d, -2147483648
@LBB0_25:
  mov ecx, eax
  inc eax
  mov dword ptr [rdx + 4*rcx], r9d
@LBB0_26:
  lea ecx, [r8 + 7]
  add r8d, 14
  test ecx, ecx
  cmovns r8d, ecx
  sar r8d, 3
  cmp eax, r8d
  jge @LBB0_40
  mov r9d, eax
  mov eax, r8d
  mov rcx, rax
  sub rcx, r9
  cmp rcx, 8
  jae @LBB0_29
  mov r10, r9
  jmp @LBB0_39
@LBB0_6:
  vbroadcastss ymm12, dword ptr [rip + LCPI0_0]
  vmovss xmm1, dword ptr [rip + LCPI0_3]
  vbroadcastss xmm2, dword ptr [rip + LCPI0_6]
  vmovaps dqword ptr [rsp + 32], xmm2
  vbroadcastss xmm2, dword ptr [rip + LCPI0_7]
  vmovaps dqword ptr [rsp], xmm2
  vbroadcastss xmm8, dword ptr [rip + LCPI0_4]
  vmovaps xmm7, dqword ptr [rsp + 32]
  vmovaps xmm11, dqword ptr [rsp]
  vpxor xmm5, xmm5, xmm5
  jmp @LBB0_7
@LBB0_9:
  mov dword ptr [rdx + 4*r10], esi
  inc r10
  add r9, 8
  cmp rax, r10
  je @LBB0_10
@LBB0_7:
  vmovups ymm9, yword ptr [rcx + 4*r9]
  vandps ymm10, ymm9, ymm12
  vextractf128 xmm14, ymm10, 1
  vmaxps xmm10, xmm10, xmm14
  vshufpd xmm14, xmm10, xmm10, 1
  vmaxps xmm10, xmm10, xmm14
  vmovshdup xmm14, xmm10
  vmaxss xmm10, xmm10, xmm14
{$ifdef fpc}
  vcvtps2ph xmm10, xmm10, 4
{$else}
  db $c4,$43,$79,$1d,$d2,$04
{$endif}
  vpextrw r11d, xmm10, 0
  mov esi, r11d
  and esi, 32512
  vmovd xmm10, esi
  vcvtph2ps xmm14, xmm10
  xor esi, esi
  vucomiss xmm14, xmm1
  jb @LBB0_9
  vmovups xmm10, dqword ptr [rcx + 4*r9 + 16]
  vmulps xmm15, xmm9, xmm8
  vmovss xmm3, dword ptr [rip + LCPI0_2]
  vdivss xmm14, xmm3, xmm14
  vbroadcastss xmm9, xmm14
  vmulps xmm15, xmm15, xmm9
  vsubps xmm15, xmm8, xmm15
  vxorps xmm0, xmm0, xmm0
  vmaxps xmm15, xmm15, xmm0
  vbroadcastss xmm13, dword ptr [rip + LCPI0_5]
  vminps xmm15, xmm15, xmm13
  vandps xmm3, xmm15, xmm7
  vorps xmm3, xmm11, xmm3
  vaddps xmm3, xmm15, xmm3
  vroundps xmm3, xmm3, 11
  vcvttps2dq xmm15, xmm3
  vmovaps xmm13, xmm1
  vpsrad xmm1, xmm15, 31
  vbroadcastss xmm2, dword ptr [rip + LCPI0_8]
  vsubps xmm3, xmm3, xmm2
  vcvttps2dq xmm3, xmm3
  vpand xmm1, xmm3, xmm1
  vpor xmm1, xmm15, xmm1
  vmovshdup xmm3, xmm10
  vmovss xmm0, dword ptr [rip + LCPI0_4]
  vmulss xmm3, xmm3, xmm0
  vmulss xmm3, xmm14, xmm3
  vsubss xmm3, xmm0, xmm3
  vmaxss xmm3, xmm3, xmm5
  vmovss xmm2, dword ptr [rip + LCPI0_5]
  vminss xmm3, xmm3, xmm2
  vbroadcastss xmm15, dword ptr [rip + LCPI0_0]
  vandnps xmm4, xmm15, xmm3
  vmovss xmm6, dword ptr [rip + LCPI0_7]
  vandps xmm6, xmm15, xmm6
  vorps xmm4, xmm6, xmm4
  vaddss xmm3, xmm3, xmm4
  vroundss xmm3, xmm3, xmm3, 11
  vcvttss2si rsi, xmm3
  vshufps xmm3, xmm10, xmm10, 255
  vmulss xmm3, xmm3, xmm0
  vmulss xmm3, xmm14, xmm3
  vsubss xmm3, xmm0, xmm3
  vmaxss xmm3, xmm3, xmm5
  vminss xmm3, xmm3, xmm2
  vandnps xmm4, xmm15, xmm3
  vorps xmm4, xmm6, xmm4
  vaddss xmm3, xmm3, xmm4
  vpsllvd xmm1, xmm1, dqword ptr [rip + LCPI0_16]
  vpand xmm1, xmm1, dqword ptr [rip + LCPI0_17]
  vshufps xmm4, xmm10, xmm10, 232
  vmulps xmm4, xmm8, xmm4
  vroundss xmm3, xmm3, xmm3, 11
  vcvttss2si rdi, xmm3
  vpshufd xmm3, xmm1, 238
  vpor xmm1, xmm1, xmm3
  vpshufd xmm3, xmm1, 85
  vpor xmm1, xmm1, xmm3
  vmulps xmm3, xmm9, xmm4
  vsubps xmm3, xmm8, xmm3
  vxorps xmm2, xmm2, xmm2
  vmaxps xmm3, xmm3, xmm2
  vbroadcastss xmm2, dword ptr [rip + LCPI0_5]
  vminps xmm3, xmm3, xmm2
  vandps xmm4, xmm3, xmm7
  vorps xmm4, xmm11, xmm4
  vaddps xmm3, xmm3, xmm4
  vroundps xmm3, xmm3, 11
  vcvttps2dq xmm4, xmm3
  vpsrad xmm6, xmm4, 31
  vbroadcastss xmm2, dword ptr [rip + LCPI0_8]
  vsubps xmm3, xmm3, xmm2
  vcvttps2dq xmm3, xmm3
  vpand xmm3, xmm3, xmm6
  vpor xmm3, xmm4, xmm3
  and esi, 7
  shl esi, 23
  vpsllvd xmm3, xmm3, dqword ptr [rip + LCPI0_18]
  vpand xmm3, xmm3, dqword ptr [rip + LCPI0_19]
  vpinsrd xmm1, xmm1, esi, 1
  vpor xmm1, xmm1, xmm3
  vpshufd xmm3, xmm1, 85
  vpor xmm1, xmm1, xmm3
  vmovd esi, xmm1
  vmovaps xmm1, xmm13
  movzx r11d, r11w
  shr r11d, 8
  shl edi, 29
  or edi, r11d
  or esi, edi
  jmp @LBB0_9
@LBB0_29:
  cmp rcx, 32
  jae @LBB0_34
  xor r8d, r8d
  jmp @LBB0_31
@LBB0_34:
  mov r8, rcx
  and r8, -32
  lea r10, [rdx + 4*r9]
  add r10, 96
  xor r11d, r11d
  vxorps xmm0, xmm0, xmm0
@LBB0_35:
  vmovups yword ptr [r10 + 4*r11 - 96], ymm0
  vmovups yword ptr [r10 + 4*r11 - 64], ymm0
  vmovups yword ptr [r10 + 4*r11 - 32], ymm0
  vmovups yword ptr [r10 + 4*r11], ymm0
  add r11, 32
  cmp r8, r11
  jne @LBB0_35
  cmp rcx, r8
  je @LBB0_40
  test cl, 24
  je @LBB0_38
@LBB0_31:
  mov r11, rcx
  and r11, -8
  lea r10, [r11 + r9]
  lea r9, [rdx + 4*r9]
  vxorps xmm0, xmm0, xmm0
@LBB0_32:
  vmovups yword ptr [r9 + 4*r8], ymm0
  add r8, 8
  cmp r11, r8
  jne @LBB0_32
  cmp rcx, r11
  jne @LBB0_39
  jmp @LBB0_40
@LBB0_38:
  add r8, r9
  mov r10, r8
@LBB0_39:
  mov dword ptr [rdx + 4*r10], 0
  inc r10
  cmp rax, r10
  jne @LBB0_39
@LBB0_40:
  vmovaps xmm6, dqword ptr [rsp + 576]
  vmovaps xmm7, dqword ptr [rsp + 592]
  vmovaps xmm8, dqword ptr [rsp + 608]
  vmovaps xmm9, dqword ptr [rsp + 624]
  vmovaps xmm10, dqword ptr [rsp + 640]
  vmovaps xmm11, dqword ptr [rsp + 656]
  vmovaps xmm12, dqword ptr [rsp + 672]
  vmovaps xmm13, dqword ptr [rsp + 688]
  vmovaps xmm14, dqword ptr [rsp + 704]
  vmovaps xmm15, dqword ptr [rsp + 720]
  add rsp, 744
  pop rdi
  pop rsi
  vzeroupper
end;
{$endif}

procedure PascalQuantizeQ3F8(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 Index:=0;
 while (Index+7)<aCount do begin
  PPasLLMUInt32Array(aQ)^[Index shr 3]:=ConvertFloat32ToQ3F8(PPasLLMFloatArray(aX)^[Index+0],
                                                           PPasLLMFloatArray(aX)^[Index+1],
                                                           PPasLLMFloatArray(aX)^[Index+2],
                                                           PPasLLMFloatArray(aX)^[Index+3],
                                                           PPasLLMFloatArray(aX)^[Index+4],
                                                           PPasLLMFloatArray(aX)^[Index+5],
                                                           PPasLLMFloatArray(aX)^[Index+6],
                                                           PPasLLMFloatArray(aX)^[Index+7]);
  inc(Index,8);
 end;
end;

procedure PascalQuantizeQ6F16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 Index:=0;
 while (Index+7)<aCount do begin
  PPasLLMUInt64Array(aQ)^[Index shr 3]:=ConvertFloat32ToQ6F16(PPasLLMFloatArray(aX)^[Index+0],
                                                            PPasLLMFloatArray(aX)^[Index+1],
                                                            PPasLLMFloatArray(aX)^[Index+2],
                                                            PPasLLMFloatArray(aX)^[Index+3],
                                                            PPasLLMFloatArray(aX)^[Index+4],
                                                            PPasLLMFloatArray(aX)^[Index+5],
                                                            PPasLLMFloatArray(aX)^[Index+6],
                                                            PPasLLMFloatArray(aX)^[Index+7]);
  inc(Index,8);
 end;
end;

procedure PascalQuantizeQ7F8(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 Index:=0;
 while (Index+7)<aCount do begin
  PPasLLMUInt64Array(aQ)^[Index shr 3]:=ConvertFloat32ToQ7F8(PPasLLMFloatArray(aX)^[Index+0],
                                                           PPasLLMFloatArray(aX)^[Index+1],
                                                           PPasLLMFloatArray(aX)^[Index+2],
                                                           PPasLLMFloatArray(aX)^[Index+3],
                                                           PPasLLMFloatArray(aX)^[Index+4],
                                                           PPasLLMFloatArray(aX)^[Index+5],
                                                           PPasLLMFloatArray(aX)^[Index+6],
                                                           PPasLLMFloatArray(aX)^[Index+7]);
  inc(Index,8);
 end;
end;

{$ifdef cpuamd64}
procedure AMD64QuantizeQ40(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const LC2:TPasLLMUInt32=TPasLLMUInt32(2147483647);
      LC3:TPasLLMUInt32=TPasLLMUInt32(956640078);
      LC4:TPasLLMUInt32=TPasLLMUInt32(1006699012);
      LC5:TPasLLMUInt32=TPasLLMUInt32(1123942400);
      LC7:TPasLLMUInt32=TPasLLMUInt32(1056964607);
      LC9:TPasLLMUInt32=TPasLLMUInt32(-2147483648);
asm
{$ifndef fpc}
 .noframe
{$endif}
 cmp r8d,31
 jle @L21
 push rbp
 mov r10,rdx
 mov edx,134744072
 vpcmpeqd xmm0,xmm0,xmm0
 mov rax,rcx
 mov rbp,rsp
 push rsi
 mov esi,r8d
 xor r8d,r8d
 push rbx
 sar esi,5
 sub rsp,160
 and rsp,-32
 sub rsp,64
 vmovaps dqword ptr [rsp+64],xmm6
 vmovd xmm6,edx
 mov edx,-252645136
 vmovaps dqword ptr [rsp+80],xmm7
 vpbroadcastd xmm7,xmm6
 vmovd xmm6,edx
 mov edx,252645135
 vmovdqa dqword ptr [rsp+32],xmm7
 vpbroadcastd xmm7,xmm6
 vmovd xmm6,edx
 vmovdqa dqword ptr [rsp+16],xmm7
 vpbroadcastd xmm7,xmm6
 vmovaps dqword ptr [rsp+96],xmm8
 vbroadcastss ymm8,dword ptr [rip+LC2]
 vmovaps dqword ptr [rsp+112],xmm9
 vbroadcastss xmm9,dword ptr [rip+LC9]
 vmovaps dqword ptr [rsp+128],xmm10
 vbroadcastss xmm10,dword ptr [rip+LC7]
 vmovaps dqword ptr [rsp+208],xmm15
 vpsrlw xmm15,xmm0,8
 vmovaps dqword ptr [rsp+144],xmm11
 vmovaps dqword ptr [rsp+160],xmm12
 vmovaps dqword ptr [rsp+176],xmm13
 vmovaps dqword ptr [rsp+192],xmm14
 vmovdqa dqword ptr [rsp],xmm7
 jmp @L9
@L26:
 vpxor xmm0,xmm0,xmm0
 lea rbx,[rax+128]
 vmovdqu dqword ptr [r10],xmm0
 vxorps xmm0,xmm0,xmm0
@L5:
 add r8d,1
 vpextrw word ptr [r10+16],xmm0,0
 mov rax,rbx
 add r10,18
 cmp esi,r8d
 jle @L25
@L9:
 vandps ymm1,ymm8,yword ptr [rax+32]
 vandps ymm0,ymm8,yword ptr [rax]
 vandps ymm2,ymm8,yword ptr [rax+96]
 vmovss xmm6,dword ptr [rip+LC3]
 vmaxps ymm0,ymm0,ymm1
 vxorps xmm1,xmm1,xmm1
 vmaxps ymm0,ymm0,ymm1
 vandps ymm1,ymm8,yword ptr [rax+64]
 vmaxps ymm1,ymm1,ymm2
 vmaxps ymm0,ymm0,ymm1
 vextractf128 xmm1,ymm0,1
 vmaxps xmm0,xmm1,xmm0
 vmovhlps xmm1,xmm0,xmm0
 vmaxps xmm1,xmm1,xmm0
 vshufps xmm0,xmm1,xmm1,85
 vmaxps xmm0,xmm0,xmm1
 vcomiss xmm6,xmm0
 ja @L26
 vmulss xmm7,xmm0,dword ptr [rip+LC4]
 vmovss xmm1,dword ptr [rip+LC5]
 lea rdx,[r10+16]
 lea rbx,[rax+128]
 vdivss xmm1,xmm1,xmm0
 vmovd r11d,xmm7
 cmp rax,rdx
 jnb @L13
 cmp r10,rbx
 jb @L11
@L13:
 vmovups xmm12,dqword ptr [rax+112]
 vmovups xmm7,dqword ptr [rax+16]
 vbroadcastss xmm1,xmm1
 vmovups xmm4,dqword ptr [rax+96]
 vmovups xmm14,dqword ptr [rax+48]
 vmovups xmm0,dqword ptr [rax]
 vmovups xmm5,dqword ptr [rax+32]
 vmovaps dqword ptr [rsp+48],xmm7
 vshufps xmm7,xmm4,xmm12,136
 vshufps xmm4,xmm4,xmm12,221
 vmulps xmm12,xmm4,xmm1
 vshufps xmm4,xmm0,dqword ptr [rsp+48],221
 vshufps xmm0,xmm0,dqword ptr [rsp+48],136
 vmulps xmm0,xmm0,xmm1
 vshufps xmm6,xmm5,xmm14,136
 vmovups xmm13,dqword ptr [rax+80]
 vmulps xmm4,xmm4,xmm1
 vmovups xmm2,dqword ptr [rax+64]
 vshufps xmm5,xmm5,xmm14,221
 vmulps xmm6,xmm6,xmm1
 vmulps xmm5,xmm5,xmm1
 vshufps xmm3,xmm2,xmm13,136
 vshufps xmm2,xmm2,xmm13,221
 vmulps xmm3,xmm3,xmm1
 vmulps xmm7,xmm7,xmm1
 vmulps xmm2,xmm2,xmm1
 vandps xmm1,xmm9,xmm0
 vandps xmm13,xmm9,xmm4
 vorps xmm1,xmm10,xmm1
 vorps xmm13,xmm10,xmm13
 vaddps xmm0,xmm0,xmm1
 vandps xmm1,xmm9,xmm6
 vaddps xmm13,xmm4,xmm13
 vorps xmm1,xmm10,xmm1
 vandps xmm4,xmm9,xmm5
 vaddps xmm1,xmm6,xmm1
 vorps xmm4,xmm10,xmm4
 vaddps xmm14,xmm5,xmm4
 vpxor xmm4,xmm4,xmm4
 vroundps xmm13,xmm13,3
 vroundps xmm0,xmm0,3
 vcvttps2dq xmm13,xmm13
 vcvttps2dq xmm0,xmm0
 vpblendw xmm5,xmm4,xmm13,85
 vpblendw xmm0,xmm4,xmm0,85
 vandps xmm13,xmm9,xmm2
 vroundps xmm1,xmm1,3
 vcvttps2dq xmm1,xmm1
 vpblendw xmm1,xmm4,xmm1,85
 vorps xmm13,xmm10,xmm13
 vpackusdw xmm1,xmm0,xmm1
 vandps xmm0,xmm9,xmm3
 vroundps xmm14,xmm14,3
 vaddps xmm2,xmm2,xmm13
 vorps xmm0,xmm10,xmm0
 vandps xmm13,xmm9,xmm12
 vcvttps2dq xmm14,xmm14
 vaddps xmm0,xmm3,xmm0
 vorps xmm13,xmm10,xmm13
 vandps xmm3,xmm9,xmm7
 vaddps xmm12,xmm12,xmm13
 vorps xmm3,xmm10,xmm3
 vpblendw xmm14,xmm4,xmm14,85
 vaddps xmm3,xmm7,xmm3
 vroundps xmm2,xmm2,3
 vcvttps2dq xmm2,xmm2
 vpand xmm1,xmm15,xmm1
 vpblendw xmm2,xmm4,xmm2,85
 vpackusdw xmm5,xmm5,xmm14
 vroundps xmm0,xmm0,3
 vcvttps2dq xmm0,xmm0
 vroundps xmm12,xmm12,3
 vcvttps2dq xmm12,xmm12
 vpblendw xmm12,xmm4,xmm12,85
 vpblendw xmm0,xmm4,xmm0,85
 vpackusdw xmm12,xmm2,xmm12
 vroundps xmm3,xmm3,3
 vcvttps2dq xmm3,xmm3
 vpblendw xmm4,xmm4,xmm3,85
 vmovdqa xmm14,dqword ptr [rsp+32]
 vpand xmm2,xmm15,xmm5
 vpackusdw xmm0,xmm0,xmm4
 vpand xmm5,xmm15,xmm12
 vpackuswb xmm2,xmm2,xmm5
 vpand xmm0,xmm15,xmm0
 vpaddb xmm2,xmm2,xmm14
 vpackuswb xmm0,xmm1,xmm0
 vpsllw xmm2,xmm2,4
 vpaddb xmm0,xmm0,xmm14
 vpand xmm2,xmm2,dqword ptr [rsp+16]
 vpand xmm0,xmm0,dqword ptr [rsp]
 vpor xmm2,xmm2,xmm0
 vmovdqu dqword ptr [r10],xmm2
@L8:
 vmovd xmm0,r11d
{$ifdef fpc}
 vcvtps2ph xmm0,xmm0,4
{$else}
 db $c4,$e3,$79,$1d,$c0,$04
{$endif}
 jmp @L5
@L25:
 vzeroupper
 vmovaps xmm6,dqword ptr [rsp+64]
 vmovaps xmm7,dqword ptr [rsp+80]
 vmovaps xmm8,dqword ptr [rsp+96]
 vmovaps xmm9,dqword ptr [rsp+112]
 vmovaps xmm10,dqword ptr [rsp+128]
 vmovaps xmm11,dqword ptr [rsp+144]
 vmovaps xmm12,dqword ptr [rsp+160]
 vmovaps xmm13,dqword ptr [rsp+176]
 vmovaps xmm14,dqword ptr [rsp+192]
 vmovaps xmm15,dqword ptr [rsp+208]
 lea rsp,[rbp-16]
 pop rbx
 pop rsi
 pop rbp
 jmp @L21
@L11:
 vmovss xmm0,dword ptr [rip+LC7]
 vmovss xmm4,dword ptr [rip+LC9]
 xor ecx,ecx
 vmovaps xmm5,xmm0
@L6:
 vmulss xmm2,xmm1,dword ptr [rax+rcx*8]
 vandps xmm3,xmm4,xmm2
 vorps xmm0,xmm0,xmm3
 vmulss xmm3,xmm1,dword ptr [rax+4+rcx*8]
 vaddss xmm0,xmm0,xmm2
 vcvttss2si r9d,xmm0
 vmovaps xmm0,xmm5
 vandps xmm2,xmm4,xmm3
 vorps xmm2,xmm5,xmm2
 vaddss xmm2,xmm2,xmm3
 add r9d,8
 and r9d,15
 vcvttss2si edx,xmm2
 add edx,8
 sal edx,4
 or edx,r9d
 mov byte ptr [r10+rcx],dl
 add rcx,1
 cmp rcx,16
 jne @L6
 jmp @L8
@L21:
end;
{$endif}

procedure PascalQuantizeQ40(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
      QMax=127.0; // Max value for int8_t
var CountGroups,GroupIndex,BaseIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloatArray;
    QGroup:PPasLLMUInt8Array;
    Value,MaxValue,Scale:TPasLLMFloat;
begin

 CountGroups:=Count div GroupSize; // Number of groups

 for GroupIndex:=0 to CountGroups-1 do begin

  BaseIndex:=GroupIndex*GroupSize; // Calculate the base index for the current group

  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[BaseIndex]); // Pointer to the current group in x

  MaxValue:=0.0; // Initialize the max value for this group
  for Index:=0 to GroupSize-1 do begin
   // Find the max absolute value in the current group
   Value:=abs(XGroup^[Index]);
   if MaxValue<Value then begin
    MaxValue:=Value;
   end;
  end;

  // Calculate the scaling factor
  Scale:=MaxValue/QMax;

  // Calculate and write the quantized values and the scaling factor
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*((GroupSize shr 1)+2)]); // Pointer to the current group in q
  if Scale<1e-6 then begin
   // If the scale is too small, set all values to zero
   for Index:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[Index]:=0; // Set to zero if scale is too small
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize shr 1]))^:=0; // Set the scale factor to zero
  end else begin
   for Index:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[Index]:=((TPasLLMUInt8(round(XGroup^[(Index*2)+0]/Scale)+8) and $f) shl 0) or
                    ((TPasLLMUInt8(round(XGroup^[(Index*2)+1]/Scale)+8) and $f) shl 4); // Quantize the values
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize shr 1]))^:=ConvertFloat32ToFloat16(Scale); // Store the scale factor in the last two bytes
  end;
 end;

end;

{$ifdef cpuamd64}
procedure AMD64QuantizeQ40NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign4xUInt32=record
      Values:array[0..3] of TPasLLMUInt32;
     end {$ifndef fpc}align 16{$endif};
const LC2:TAlign4xUInt32=(Values:(TPasLLMUInt32(2147483647),0,0,0));
      LC3:TPasLLMUInt32=TPasLLMUInt32(897988541);
      LC4:TPasLLMUInt32=TPasLLMUInt32(1065353216);
      LC5:TAlign4xUInt32=(Values:(TPasLLMUInt32(2147483647),0,0,0));
      LC6:TPasLLMUInt32=TPasLLMUInt32(1090519040);
      LC7:TAlign4xUInt32=(Values:(TPasLLMUInt32(-2147483648),0,0,0));
      LC8:TPasLLMUInt32=TPasLLMUInt32(1080033280);
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d, 31
  jle @L22
  push rbp
  sar r8d, 5
  mov r9, rdx
  xor r11d, r11d
  mov r10d, 1
  mov rbp, rsp
  push rsi
  push rbx
  sub rsp, 96
  vmovss xmm1, dword ptr [rip+LC4]
  vmovss xmm2, dword ptr [rip+LC6]
  vmovss xmm4, dword ptr [rip+LC7]
  and rsp, -32
  vmovss xmm3, dword ptr [rip+LC8]
  vmovaps dqword ptr [rsp+48], xmm9
  vpxor xmm9, xmm9, xmm9
  vmovaps dqword ptr [rsp], xmm6
  vbroadcastss ymm6, dword ptr [rip+LC2]
  vmovaps dqword ptr [rsp+16], xmm7
  vmovaps ymm7, ymm9
  vmovaps dqword ptr [rsp+32], xmm8
  vmovss xmm8, dword ptr [rip+LC3]
  vmovaps dqword ptr [rsp+64], xmm10
  vmovaps dqword ptr [rsp+80], xmm11
  jmp @L11
@L27:
  vmovdqu dqword ptr [r9], xmm9
  vxorps xmm0, xmm0, xmm0
@L5:
  add r11d, 1
  vpextrw word ptr [r9+16], xmm0, 0
  sub rcx, -128
  add r9, 18
  cmp r8d, r11d
  jle @L26
@L11:
  vandps ymm5, ymm6, yword ptr [rcx+32]
  vandps ymm0, ymm6, yword ptr [rcx]
  vandps ymm10, ymm6, yword ptr [rcx+96]
  vmaxps ymm0, ymm0, ymm5
  vandps ymm5, ymm6, yword ptr [rcx+64]
  vmaxps ymm5, ymm5, ymm10
  vmaxps ymm0, ymm0, ymm7
  vmaxps ymm0, ymm0, ymm5
  vextractf128 xmm5, ymm0, $1
  vmaxps xmm5, xmm5, xmm0
  vmovhlps xmm0, xmm5, xmm5
  vmaxps xmm0, xmm0, xmm5
  vshufps xmm5, xmm0, xmm0, 85
  vmaxps xmm5, xmm5, xmm0
  vcomiss xmm8, xmm5
  ja @L27
  vdivss xmm11, xmm1, xmm5
  xor edx, edx
@L10:
  vmulss xmm0, xmm11, dword ptr [rcx+rdx*8]
  mov eax, 7
  vandps xmm10, xmm0, dqword ptr [rip+LC5]
  vfmadd132ss xmm10, xmm1, xmm2
  vandps xmm0, xmm4, xmm0
  vorps xmm0, xmm3, xmm0
  vsqrtss xmm10, xmm10, xmm10
  vsubss xmm10, xmm10, xmm1
  vfmadd132ss xmm0, xmm2, xmm10
  vcvtss2si rbx, xmm0
  vmulss xmm0, xmm11, dword ptr [rcx+4+rdx*8]
  vandps xmm10, xmm0, dqword ptr [rip+LC5]
  vfmadd132ss xmm10, xmm1, xmm2
  cmp bl, al
  vandps xmm0, xmm4, xmm0
  cmovle eax, ebx
  vorps xmm0, xmm3, xmm0
  add eax, 8
  cmp bl, -8
  vsqrtss xmm10, xmm10, xmm10
  cmovle eax, r10d
  vsubss xmm10, xmm10, xmm1
  vfmadd132ss xmm0, xmm2, xmm10
  vcvtss2si rbx, xmm0
  cmp bl, -7
  jl @L7
  mov esi, 7
  cmp bl, sil
  cmovg ebx, esi
  add ebx, 8
  sal ebx, 4
  or ebx, eax
  mov byte ptr [r9+rdx], bl
  add rdx, 1
  cmp rdx, 16
  jne @L10
  vinsertps xmm0, xmm5, xmm5, $e
{$ifdef fpc}
  vcvtps2ph xmm0,xmm0,4
{$else}
  db $c4,$e3,$79,$1d,$c0,$04
{$endif}
  jmp @L5
@L7:
  or eax, 16
  mov byte ptr [r9+rdx], al
  add rdx, 1
  cmp rdx, 16
  jne @L10
  vinsertps xmm0, xmm5, xmm5, $e
{$ifdef fpc}
  vcvtps2ph xmm0,xmm0,4
{$else}
  db $c4,$e3,$79,$1d,$c0,$04
{$endif}
  jmp @L5
@L26:
  vzeroupper
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp+16]
  vmovaps xmm8, dqword ptr [rsp+32]
  vmovaps xmm9, dqword ptr [rsp+48]
  vmovaps xmm10, dqword ptr [rsp+64]
  vmovaps xmm11, dqword ptr [rsp+80]
  lea rsp, [rbp-16]
  pop rbx
  pop rsi
  pop rbp
@L22:
end;
{$endif}

procedure PascalQuantizeQ40NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
var CountGroups,GroupIndex,BaseIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloatArray;
    QGroup:PPasLLMUInt8Array;
    Value,MaxValue,Scale:TPasLLMFloat;
begin

 CountGroups:=Count div GroupSize; // Number of groups

 for GroupIndex:=0 to CountGroups-1 do begin

  BaseIndex:=GroupIndex*GroupSize; // Calculate the base index for the current group

  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[BaseIndex]); // Pointer to the current group in x

  MaxValue:=0.0; // Initialize the max value for this group
  for Index:=0 to GroupSize-1 do begin
   // Find the max absolute value in the current group
   Value:=abs(XGroup^[Index]);
   if MaxValue<Value then begin
    MaxValue:=Value;
   end;
  end;

  // Calculate the scaling factor
  Scale:=MaxValue;

  // Calculate and write the quantized values and the scaling factor
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*((GroupSize shr 1)+2)]); // Pointer to the current group in q
  if Scale<1e-6 then begin
   // If the scale is too small, set all values to zero
   for Index:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[Index]:=0; // Set to zero if scale is too small
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize shr 1]))^:=0; // Set the scale factor to zero
  end else begin
   for Index:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[Index]:=(EncodeQ40NLValueNibble(XGroup^[(Index*2)+0]/Scale) shl 0) or
                    (EncodeQ40NLValueNibble(XGroup^[(Index*2)+1]/Scale) shl 4); // Quantize the values
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize shr 1]))^:=ConvertFloat32ToFloat16(Scale); // Store the scale factor in the last two bytes
  end;
 end;

end;

{$ifdef cpuamd64}
procedure AMD64QuantizeQ41NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign4xUInt32=record
      Values:array[0..3] of TPasLLMUInt32;
     end {$ifndef fpc}align 16{$endif};
const LC2:TAlign4xUInt32=(Values:(TPasLLMUInt32(2147483647),0,0,0));
      LC3:TPasLLMUInt32=TPasLLMUInt32(897988541);
      LC4:TPasLLMUInt32=TPasLLMUInt32(1065353216);
      LC5:TAlign4xUInt32=(Values:(TPasLLMUInt32(2147483647),0,0,0));
      LC6:TAlign4xUInt32=(Values:(TPasLLMUInt32(-2147483648),0,0,0));
      LC7:TPasLLMUInt32=TPasLLMUInt32(1088421888);
      LC8:TPasLLMUInt32=TPasLLMUInt32(1090519040);
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d, 31
  jle @L22
  push rbp
  sar r8d, 5
  mov r9, rdx
  xor r11d, r11d
  mov r10d, 1
  mov rbp, rsp
  push rsi
  push rbx
  sub rsp, 96
  vmovss xmm3, dword ptr [rip+LC7]
  vbroadcastss ymm5, dword ptr [rip+LC2]
  vmovss xmm1, dword ptr [rip+LC6]
  and rsp, -32
  vmovss xmm2, dword ptr [rip+LC8]
  vmovaps dqword ptr [rsp+32], xmm8
  vpxor xmm8, xmm8, xmm8
  vmovaps dqword ptr [rsp], xmm6
  vmovaps ymm6, ymm8
  vmovaps dqword ptr [rsp+16], xmm7
  vmovss xmm7, dword ptr [rip+LC3]
  vmovaps dqword ptr [rsp+48], xmm9
  vmovss xmm9, dword ptr [rip+LC4]
  vmovaps dqword ptr [rsp+64], xmm10
  vmovaps dqword ptr [rsp+80], xmm11
  jmp @L11
@L27:
  vmovdqu dqword ptr [r9], xmm8
  vxorps xmm0, xmm0, xmm0
@L5:
  add r11d, 1
  vpextrw word ptr [r9+16], xmm0, 0
  sub rcx, -128
  add r9, 18
  cmp r8d, r11d
  jle @L26
@L11:
  vandps ymm4, ymm5, yword ptr [rcx+32]
  vandps ymm0, ymm5, yword ptr [rcx]
  vandps ymm10, ymm5, yword ptr [rcx+96]
  vmaxps ymm0, ymm0, ymm4
  vandps ymm4, ymm5, yword ptr [rcx+64]
  vmaxps ymm4, ymm4, ymm10
  vmaxps ymm0, ymm0, ymm6
  vmaxps ymm0, ymm0, ymm4
  vextractf128 xmm4, ymm0, $1
  vmaxps xmm4, xmm4, xmm0
  vmovhlps xmm0, xmm4, xmm4
  vmaxps xmm0, xmm0, xmm4
  vshufps xmm4, xmm0, xmm0, 85
  vmaxps xmm4, xmm4, xmm0
  vcomiss xmm7, xmm4
  ja @L27
  vdivss xmm10, xmm9, xmm4
  xor edx, edx
@L10:
  vmulss xmm11, xmm10, dword ptr [rcx+rdx*8]
  mov eax, 7
  vandps xmm0, xmm11, dqword ptr [rip+LC5]
  vsqrtss xmm0, xmm0, xmm0
  vandps xmm11, xmm1, xmm11
  vandnps xmm0, xmm1, xmm0
  vorps xmm0, xmm0, xmm11
  vmulss xmm11, xmm10, dword ptr [rcx+4+rdx*8]
  vfmadd132ss xmm0, xmm2, xmm3
  vcvtss2si rsi, xmm0
  vandps xmm0, xmm11, dqword ptr [rip+LC5]
  vandps xmm11, xmm1, xmm11
  vsqrtss xmm0, xmm0, xmm0
  cmp sil, al
  vandnps xmm0, xmm1, xmm0
  cmovle eax, esi
  cmp sil, -8
  vorps xmm0, xmm0, xmm11
  vfmadd132ss xmm0, xmm2, xmm3
  lea ebx, [rax+8]
  cmovle ebx, r10d
  vcvtss2si rax, xmm0
  cmp al, -7
  jl @L7
  mov esi, 7
  cmp al, sil
  cmovg eax, esi
  add eax, 8
  sal eax, 4
  or eax, ebx
  mov byte ptr [r9+rdx], al
  add rdx, 1
  cmp rdx, 16
  jne @L10
  vinsertps xmm0, xmm4, xmm4, $e
{$ifdef fpc}
  vcvtps2ph xmm0, xmm0, 4
{$else}
  db $c4,$e3,$79,$1d,$c0,$04
{$endif}
  jmp @L5
@L7:
  or ebx, 16
  mov byte ptr [r9+rdx], bl
  add rdx, 1
  cmp rdx, 16
  jne @L10
  vinsertps xmm0, xmm4, xmm4, $e
{$ifdef fpc}
  vcvtps2ph xmm0, xmm0, 4
{$else}
  db $c4,$e3,$79,$1d,$c0,$04
{$endif}
  jmp @L5
@L26:
  vzeroupper
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp+16]
  vmovaps xmm8, dqword ptr [rsp+32]
  vmovaps xmm9, dqword ptr [rsp+48]
  vmovaps xmm10, dqword ptr [rsp+64]
  vmovaps xmm11, dqword ptr [rsp+80]
  lea rsp, [rbp-16]
  pop rbx
  pop rsi
  pop rbp
@L22:
end;
{$endif}

procedure PascalQuantizeQ41NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
var CountGroups,GroupIndex,BaseIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloatArray;
    QGroup:PPasLLMUInt8Array;
    Value,MaxValue,Scale:TPasLLMFloat;
begin

 CountGroups:=Count div GroupSize; // Number of groups

 for GroupIndex:=0 to CountGroups-1 do begin

  BaseIndex:=GroupIndex*GroupSize; // Calculate the base index for the current group

  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[BaseIndex]); // Pointer to the current group in x

  MaxValue:=0.0; // Initialize the max value for this group
  for Index:=0 to GroupSize-1 do begin
   // Find the max absolute value in the current group
   Value:=abs(XGroup^[Index]);
   if MaxValue<Value then begin
    MaxValue:=Value;
   end;
  end;

  // Calculate the scaling factor
  Scale:=MaxValue;

  // Calculate and write the quantized values and the scaling factor
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*((GroupSize shr 1)+2)]); // Pointer to the current group in q
  if Scale<1e-6 then begin
   // If the scale is too small, set all values to zero
   for Index:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[Index]:=0; // Set to zero if scale is too small
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize shr 1]))^:=0; // Set the scale factor to zero
  end else begin
   for Index:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[Index]:=(EncodeQ41NLValueNibble(XGroup^[(Index*2)+0]/Scale) shl 0) or
                    (EncodeQ41NLValueNibble(XGroup^[(Index*2)+1]/Scale) shl 4); // Quantize the values
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize shr 1]))^:=ConvertFloat32ToFloat16(Scale); // Store the scale factor in the last two bytes
  end;
 end;

end;

{$ifdef cpuamd64}
procedure AMD64QuantizeQ42NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($358637bd);
      LCPI0_2:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_3:TPasLLMUInt32=TPasLLMUInt32($bf800000);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($3e124925);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($7f800000);
      LCPI0_6:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_7:TPasLLMUInt32=TPasLLMUInt32($40800000);
      LCPI0_8:TPasLLMUInt32=TPasLLMUInt32($40000000);
      LCPI0_9:TPasLLMUInt32=TPasLLMUInt32($c0400000);
      LCPI0_10:TPasLLMUInt32=TPasLLMUInt32($bf000000);
      LCPI0_11:TPasLLMUInt32=TPasLLMUInt32($00800000);
      LCPI0_12:TPasLLMUInt32=TPasLLMUInt32($3f000000);
      LCPI0_13:TPasLLMUInt32=TPasLLMUInt32($80000000);
      LCPI0_14:TPasLLMUInt32=TPasLLMUInt32($40e00000);
      LCPI0_15:TPasLLMUInt32=TPasLLMUInt32($3effffff);
      LCPI0_16:TAlign16xUInt8=(Values:(249,249,249,249,249,249,249,249,0,0,0,0,0,0,0,0));
      LCPI0_17:TAlign16xUInt8=(Values:(7,7,7,7,7,7,7,7,0,0,0,0,0,0,0,0));
      LCPI0_18:TAlign16xUInt8=(Values:(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15));
      LCPI0_19:TAlign16xUInt8=(Values:(8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8));
      LCPI0_22:TAlign16xUInt8=(Values:(0,2,4,6,8,10,12,14,0,0,0,0,0,0,0,0));
      LCPI0_23:TAlign16xUInt8=(Values:(1,3,5,7,9,11,13,15,0,0,0,0,0,0,0,0));
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d, 32
  jl @LBB0_15
  push r14
  push rsi
  push rdi
  push rbp
  push rbx
  sub rsp, 672
  vmovdqa dqword ptr [rsp + 656], xmm15
  vmovaps dqword ptr [rsp + 640], xmm14
  vmovaps dqword ptr [rsp + 624], xmm13
  vmovdqa dqword ptr [rsp + 608], xmm12
  vmovaps dqword ptr [rsp + 592], xmm11
  vmovaps dqword ptr [rsp + 576], xmm10
  vmovaps dqword ptr [rsp + 560], xmm9
  vmovaps dqword ptr [rsp + 544], xmm8
  vmovdqa dqword ptr [rsp + 528], xmm7
  vmovaps dqword ptr [rsp + 512], xmm6
  shr r8d, 5
  xor eax, eax
  vbroadcastss xmm5, dword ptr [rip + LCPI0_0]
  vxorps xmm6, xmm6, xmm6
  vbroadcastss ymm11, dword ptr [rip + LCPI0_2]
  mov r9, rcx
  vxorps xmm9, xmm9, xmm9
  vpxor xmm4, xmm4, xmm4
  vbroadcastss ymm13, dword ptr [rip + LCPI0_0]
  jmp @LBB0_2
@LBB0_12:
  vmovdqu xmm2, dqword ptr [rip + LCPI0_18]
  vpand xmm0, xmm2, dqword ptr [rsp + 16]
  vmovdqu xmm3, dqword ptr [rip + LCPI0_19]
  vpxor xmm0, xmm0, xmm3
  vmovq xmm4, qword ptr [rip + LCPI0_22]
  vpshufb xmm1, xmm0, xmm4
  vmovq xmm5, qword ptr [rip + LCPI0_23]
  vpshufb xmm0, xmm0, xmm5
  vpsllw xmm0, xmm0, 4
  vpand xmm2, xmm2, dqword ptr [rsp + 32]
  vpxor xmm2, xmm2, xmm3
  vpshufb xmm3, xmm2, xmm4
  vpunpcklqdq xmm1, xmm1, xmm3
  vpshufb xmm2, xmm2, xmm5
  vpsllw xmm2, xmm2, 4
  vpunpcklqdq xmm0, xmm0, xmm2
  vpor xmm0, xmm0, xmm1
  vmovdqu dqword ptr [r10], xmm0
  mov byte ptr [r10 + 16], r11b
  add sil, -127
  mov byte ptr [r10 + 17], sil
  vbroadcastss xmm5, dword ptr [rip + LCPI0_0]
  vxorps xmm6, xmm6, xmm6
  vpxor xmm4, xmm4, xmm4
  inc rax
  sub r9, -128
  cmp rax, r8
  je @LBB0_14
@LBB0_2:
  mov r10, rax
  shl r10, 7
  vmovss xmm0, dword ptr [rcx + r10]
  vmovss xmm1, dword ptr [rcx + r10 + 4]
  vmovss xmm2, dword ptr [rcx + r10 + 8]
  vmovss xmm3, dword ptr [rcx + r10 + 12]
  vandps xmm0, xmm0, xmm5
  vmaxss xmm0, xmm0, xmm6
  vandps xmm1, xmm1, xmm5
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmaxss xmm0, xmm1, xmm0
  vandps xmm1, xmm3, xmm5
  vmovss xmm2, dword ptr [rcx + r10 + 16]
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 20]
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmaxss xmm0, xmm1, xmm0
  vmovss xmm1, dword ptr [rcx + r10 + 24]
  vandps xmm1, xmm1, xmm5
  vmovss xmm2, dword ptr [rcx + r10 + 28]
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 32]
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 36]
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmaxss xmm0, xmm1, xmm0
  vmovss xmm1, dword ptr [rcx + r10 + 40]
  vandps xmm1, xmm1, xmm5
  vmovss xmm2, dword ptr [rcx + r10 + 44]
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 48]
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 52]
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 56]
  vandps xmm2, xmm2, xmm5
  vmaxss xmm1, xmm2, xmm1
  vmaxss xmm1, xmm1, xmm0
  vmovss xmm0, dword ptr [rcx + r10 + 60]
  vandps xmm2, xmm0, xmm5
  vmovss xmm0, dword ptr [rcx + r10 + 64]
  vandps xmm3, xmm0, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 68]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 72]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 76]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 80]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 84]
  vandps xmm2, xmm2, xmm5
  vmovss xmm3, dword ptr [rcx + r10 + 88]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 92]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 96]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 100]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 104]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 108]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 112]
  vandps xmm2, xmm2, xmm5
  vmovss xmm3, dword ptr [rcx + r10 + 116]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 120]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 124]
  vandps xmm3, xmm3, xmm5
  vmaxss xmm2, xmm3, xmm2
  vmaxss xmm1, xmm2, xmm1
  vucomiss xmm1, xmm6
  jbe @LBB0_3
{$ifdef fpc}
  vcvtps2ph xmm2, xmm1, 4
{$else}
  db $c4,$e3,$79,$1d,$ca,$04
{$endif}
  vcvtph2ps xmm3, xmm2
  vucomiss xmm1, xmm3
  seta r10b
  vpextrw esi, xmm2, 0
  movzx r11d, si
  cmp r11d, 31743
  setb r11b
  and r11b, r10b
  movzx r11d, r11b
  add r11d, esi
  mov r10d, r11d
  and r10d, 32512
  vmovd xmm1, r10d
  vcvtph2ps xmm1, xmm1
  lea r10, [rax + 8*rax]
  lea r10, [rdx + 2*r10]
  vucomiss xmm1, dword ptr [rip + LCPI0_1]
  jbe @LBB0_5
  mov rsi, rax
  shl rsi, 5
  vmovss xmm2, dword ptr [rip + LCPI0_2]
  vdivss xmm2, xmm2, xmm1
  vbroadcastss ymm2, xmm2
  vmulps ymm3, ymm2, yword ptr [rcx + 4*rsi]
  vbroadcastss ymm5, dword ptr [rip + LCPI0_3]
  vmaxps ymm3, ymm3, ymm5
  vminps ymm3, ymm11, ymm3
  vmovups yword ptr [rsp + 384], ymm3
  vmulps ymm3, ymm2, yword ptr [rcx + 4*rsi + 32]
  shr r11d, 8
  vmaxps ymm3, ymm3, ymm5
  vminps ymm3, ymm11, ymm3
  vmovups yword ptr [rsp + 416], ymm3
  vinsertps xmm0, xmm0, dword ptr [rcx + 4*rsi + 68], 16
  vinsertf128 ymm0, ymm0, dqword ptr [rcx + 4*rsi + 80], 1
  vmovddup xmm3, qword ptr [rcx + 4*rsi + 72]
  vblendps ymm0, ymm0, ymm3, 12
  vmulps ymm0, ymm0, ymm2
  vmaxps ymm0, ymm0, ymm5
  vminps ymm0, ymm11, ymm0
  vmovups yword ptr [rsp + 448], ymm0
  vmulps ymm0, ymm2, yword ptr [rcx + 4*rsi + 96]
  vmaxps ymm0, ymm0, ymm5
  vminps ymm0, ymm11, ymm0
  vmovups yword ptr [rsp + 480], ymm0
  vmulss xmm0, xmm1, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm10, xmm0
  xor edi, edi
  xor esi, esi
  vmovss xmm0, dword ptr [rip + LCPI0_5]
  vmovss dword ptr [rsp + 12], xmm0
  vmovups yword ptr [rsp + 192], ymm10
  jmp @LBB0_7
@LBB0_11:
  inc edi
  cmp edi, 255
  je @LBB0_12
@LBB0_7:
  vcvtsi2ss xmm0, xmm13, edi
  vmulss xmm0, xmm0, dword ptr [rip + LCPI0_6]
  vmovss xmm3, dword ptr [rip + LCPI0_3]
  vaddss xmm2, xmm0, xmm3
  vmulss xmm1, xmm2, dword ptr [rip + LCPI0_7]
  vmovss xmm4, dword ptr [rip + LCPI0_8]
  vsubss xmm0, xmm4, xmm0
  vucomiss xmm2, xmm3
  seta bl
  vmulss xmm3, xmm0, xmm0
  vmovss xmm6, dword ptr [rip + LCPI0_2]
  vucomiss xmm2, xmm6
  setb bpl
  vbroadcastss ymm4, xmm2
  vbroadcastss xmm5, dword ptr [rip + LCPI0_0]
  vmovups yword ptr [rsp + 352], ymm4
  vandps xmm5, xmm4, xmm5
  vucomiss xmm5, dword ptr [rip + LCPI0_1]
  setb r14b
  vmovd xmm5, ebx
  vpbroadcastb xmm4, xmm5
  vmovd xmm5, ebp
  vpbroadcastb xmm7, xmm5
  vmovd xmm5, r14d
  vpbroadcastb xmm5, xmm5
  vbroadcastss ymm0, xmm0
  vmovups yword ptr [rsp + 320], ymm0
  vbroadcastss ymm0, xmm3
  vmovups yword ptr [rsp + 288], ymm0
  vbroadcastss ymm0, xmm1
  vmovups yword ptr [rsp + 256], ymm0
  vpor xmm0, xmm5, xmm7
  vmovdqa dqword ptr [rsp + 96], xmm0
  vmovdqa dqword ptr [rsp + 112], xmm5
  vpandn xmm0, xmm5, xmm7
  vpandn xmm1, xmm4, xmm0
  vmovdqa dqword ptr [rsp + 64], xmm1
  vdivss xmm2, xmm6, xmm2
  vbroadcastss ymm1, xmm2
  vmovups yword ptr [rsp + 224], ymm1
  vmovdqa dqword ptr [rsp + 128], xmm4
  vmovdqa dqword ptr [rsp + 80], xmm0
  vpand xmm0, xmm0, xmm4
  vmovdqa dqword ptr [rsp + 48], xmm0
  vxorps xmm8, xmm8, xmm8
  xor ebx, ebx
@LBB0_8:
  vmovups ymm2, yword ptr [rsp + 4*rbx + 384]
  vandps ymm15, ymm13, ymm2
  vmaxps ymm7, ymm15, ymm9
  vpxor xmm4, xmm4, xmm4
  vrsqrtps ymm9, ymm7
  vmulps ymm10, ymm9, ymm7
  vbroadcastss ymm14, dword ptr [rip + LCPI0_9]
  vfmadd213ps ymm9, ymm10, ymm14
  vbroadcastss ymm3, dword ptr [rip + LCPI0_10]
  vmulps ymm10, ymm10, ymm3
  vmulps ymm9, ymm10, ymm9
  vandps ymm7, ymm13, ymm7
  vbroadcastss ymm1, dword ptr [rip + LCPI0_11]
  vcmpleps ymm7, ymm1, ymm7
  vandps ymm9, ymm9, ymm7
  vcmpleps ymm7, ymm9, ymm11
  vextractf128 xmm10, ymm7, 1
  vpackssdw xmm0, xmm7, xmm10
  vmovdqa dqword ptr [rsp + 144], xmm0
  vsubps ymm7, ymm11, ymm15
  vmaxps ymm7, ymm7, ymm4
  vrsqrtps ymm10, ymm7
  vmovaps ymm0, ymm11
  vmulps ymm11, ymm10, ymm7
  vfmadd213ps ymm10, ymm11, ymm14
  vmulps ymm11, ymm11, ymm3
  vmulps ymm10, ymm11, ymm10
  vandps ymm7, ymm13, ymm7
  vcmpleps ymm7, ymm1, ymm7
  vandps ymm7, ymm10, ymm7
  vsubps ymm10, ymm0, ymm7
  vcmpltps ymm7, ymm10, ymm4
  vextractf128 xmm11, ymm7, 1
  vpackssdw xmm7, xmm7, xmm11
  vcmpltps ymm11, ymm0, ymm10
  vextractf128 xmm5, ymm11, 1
  vpackssdw xmm11, xmm11, xmm5
  vpmovzxwd ymm5, dqword ptr [rsp + 112]
  vpslld ymm5, ymm5, 31
  vblendvps ymm5, ymm9, ymm15, ymm5
  vmovups ymm1, yword ptr [rsp + 256]
  vfmadd213ps ymm15, ymm1, yword ptr [rsp + 288]
  vmaxps ymm9, ymm15, ymm4
  vrsqrtps ymm15, ymm9
  vmovdqa xmm12, dqword ptr [rsp + 64]
  vpandn xmm3, xmm7, xmm12
  vpand xmm3, xmm11, xmm3
  vmulps ymm6, ymm9, ymm15
  vfmadd213ps ymm15, ymm6, ymm14
  vbroadcastss ymm1, dword ptr [rip + LCPI0_10]
  vmulps ymm6, ymm6, ymm1
  vmulps ymm6, ymm15, ymm6
  vandps ymm9, ymm9, ymm13
  vbroadcastss ymm1, dword ptr [rip + LCPI0_11]
  vcmpleps ymm9, ymm1, ymm9
  vandps ymm6, ymm9, ymm6
  vmovups ymm1, yword ptr [rsp + 320]
  vsubps ymm6, ymm6, ymm1
  vbroadcastss ymm9, dword ptr [rip + LCPI0_12]
  vmulps ymm6, ymm9, ymm6
  vmulps ymm9, ymm6, yword ptr [rsp + 224]
  vcmpltps ymm6, ymm9, ymm4
  vextractf128 xmm15, ymm6, 1
  vpackssdw xmm6, xmm6, xmm15
  vpor xmm15, xmm7, dqword ptr [rsp + 128]
  vpor xmm11, xmm15, xmm11
  vmovdqa xmm4, dqword ptr [rsp + 144]
  vpor xmm14, xmm4, dqword ptr [rsp + 96]
  vpmovzxwd ymm14, xmm14
  vpslld ymm14, ymm14, 31
  vblendvps ymm5, ymm0, ymm5, ymm14
  vpand xmm7, xmm12, xmm7
  vpmovzxwd ymm7, xmm7
  vpslld ymm7, ymm7, 31
  vpsrad ymm7, ymm7, 31
  vpandn ymm5, ymm7, ymm5
  vpandn xmm7, xmm11, dqword ptr [rsp + 80]
  vmovaps ymm11, ymm0
  vpmovzxwd ymm7, xmm7
  vpslld ymm7, ymm7, 31
  vblendvps ymm5, ymm5, ymm10, ymm7
  vcmpltps ymm7, ymm0, ymm9
  vextractf128 xmm10, ymm7, 1
  vpackssdw xmm7, xmm7, xmm10
  vmovdqu xmm10, dqword ptr [rip + LCPI0_17]
  vmovdqu xmm4, dqword ptr [rip + LCPI0_16]
  vbroadcastss ymm0, dword ptr [rip + LCPI0_14]
  vpmovzxwd ymm3, xmm3
  vpslld ymm3, ymm3, 31
  vblendvps ymm3, ymm5, ymm11, ymm3
  vmovdqa xmm12, dqword ptr [rsp + 48]
  vpand xmm5, xmm12, xmm6
  vpmovzxwd ymm5, xmm5
  vpslld ymm5, ymm5, 31
  vpsrad ymm5, ymm5, 31
  vpandn ymm3, ymm5, ymm3
  vpor xmm5, xmm6, xmm7
  vpandn xmm5, xmm5, xmm12
  vpmovzxwd ymm5, xmm5
  vpslld ymm5, ymm5, 31
  vblendvps ymm3, ymm3, ymm9, ymm5
  vxorps xmm9, xmm9, xmm9
  vpandn xmm5, xmm6, xmm12
  vpand xmm5, xmm5, xmm7
  vpmovzxwd ymm5, xmm5
  vpslld ymm5, ymm5, 31
  vblendvps ymm3, ymm3, ymm11, ymm5
  vcmpleps ymm2, ymm9, ymm2
  vbroadcastss ymm5, dword ptr [rip + LCPI0_13]
  vxorps ymm6, ymm3, ymm5
  vblendvps ymm2, ymm6, ymm3, ymm2
  vmulps ymm2, ymm2, ymm0
  vandps ymm3, ymm2, ymm5
  vbroadcastss ymm5, dword ptr [rip + LCPI0_15]
  vorps ymm3, ymm3, ymm5
  vaddps ymm2, ymm2, ymm3
  vroundps ymm2, ymm2, 11
  vcvttps2dq ymm2, ymm2
  vextracti128 xmm3, ymm2, 1
  vpackssdw xmm2, xmm2, xmm3
  vpacksswb xmm2, xmm2, xmm2
  vpmaxsb xmm2, xmm2, xmm4
  vpminsb xmm2, xmm2, xmm10
  vmovups ymm10, yword ptr [rsp + 192]
  vbroadcastss ymm0, dword ptr [rip + LCPI0_4]
  vmovq qword ptr [rsp + rbx + 160], xmm2
  vpmovsxbd ymm2, xmm2
  vcvtdq2ps ymm2, ymm2
  vmulps ymm3, ymm2, ymm0
  vandps ymm3, ymm13, ymm3
  vfmadd132ps ymm3, ymm1, yword ptr [rsp + 352]
  vmulps ymm2, ymm10, ymm2
  vfnmadd213ps ymm2, ymm3, yword ptr [r9 + 4*rbx]
  vfmadd231ps ymm8, ymm2, ymm2
  add rbx, 8
  cmp rbx, 32
  jne @LBB0_8
  vextractf128 xmm0, ymm8, 1
  vaddps xmm0, xmm8, xmm0
  vshufpd xmm1, xmm0, xmm0, 1
  vaddps xmm0, xmm0, xmm1
  vmovshdup xmm1, xmm0
  vaddss xmm0, xmm0, xmm1
  vucomiss xmm0, dword ptr [rsp + 12]
  jae @LBB0_11
  vmovaps xmm1, dqword ptr [rsp + 160]
  vmovaps dqword ptr [rsp + 16], xmm1
  vmovaps xmm1, dqword ptr [rsp + 176]
  vmovaps dqword ptr [rsp + 32], xmm1
  vmovss dword ptr [rsp + 12], xmm0
  mov esi, edi
  jmp @LBB0_11
@LBB0_3:
  lea r10, [rax + 8*rax]
  lea r10, [rdx + 2*r10]
@LBB0_5:
  vmovdqu dqword ptr [r10], xmm4
  mov word ptr [r10 + 16], 0
  inc rax
  sub r9, -128
  cmp rax, r8
  jne @LBB0_2
@LBB0_14:
  vmovaps xmm6, dqword ptr [rsp + 512]
  vmovaps xmm7, dqword ptr [rsp + 528]
  vmovaps xmm8, dqword ptr [rsp + 544]
  vmovaps xmm9, dqword ptr [rsp + 560]
  vmovaps xmm10, dqword ptr [rsp + 576]
  vmovaps xmm11, dqword ptr [rsp + 592]
  vmovaps xmm12, dqword ptr [rsp + 608]
  vmovaps xmm13, dqword ptr [rsp + 624]
  vmovaps xmm14, dqword ptr [rsp + 640]
  vmovaps xmm15, dqword ptr [rsp + 656]
  add rsp, 672
  pop rbx
  pop rbp
  pop rdi
  pop rsi
  pop r14
@LBB0_15:
  vzeroupper
end;
{$endif}

function GroupReconstructionErrorQ42NL(const XGroup:PPasLLMFloatArray;const aScale,aCurve:TPasLLMFloat):TPasLLMFloat;
const GroupSize=32;
var Index:TPasLLMInt32;
    InvScale,x:TPasLLMFloat;
begin
 result:=0.0;
 InvScale:=1.0/aScale;
 for Index:=0 to GroupSize-1 do begin
  x:=XGroup^[Index];
  result:=result+sqr(x-(DecodeQ42NLValueNibble(EncodeQ42NLValueNibble(x*InvScale,aCurve),aCurve)*aScale));
 end;
end;

procedure PascalQuantizeQ42NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
      MaxBisectionIterations=12; // number of curve search iterations per group
var CountGroups,GroupIndex,BaseIndex,Index,ByteIndex:TPasLLMInt32;
    XGroup:PPasLLMFloatArray;
    QGroup:PPasLLMUInt8Array;
    Value,MaxValue,Scale,ScaleRounded,ScaleUp,Curve,LowCurve,HighCurve,
    MidCurveCandidate,LowCurveCandidate,HighCurveCandidate,CurveCandidateStep,ErrorLeft,ErrorRight,ErrorMid,
    BestCurve,BestError:TPasLLMFloat;
    ScaleFP8:TPasLLMUInt8;
begin

 CountGroups:=Count div GroupSize; // Number of groups

 for GroupIndex:=0 to CountGroups-1 do begin

  BaseIndex:=GroupIndex*GroupSize; // Calculate the base index for the current group
  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[BaseIndex]); // Pointer to the current group in x
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*((GroupSize shr 1)+2)]); // Pointer to the current group in q

  // Find the max absolute value in the current group
  MaxValue:=0.0;
  for Index:=0 to GroupSize-1 do begin
   Value:=abs(XGroup^[Index]);
   if MaxValue<Value then begin
    MaxValue:=Value;
   end;
  end;

  // Calculate the scaling factor
  Scale:=MaxValue;

  if Scale<1e-6 then begin

  // If the scale is too small, set all values to zero
   for ByteIndex:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[ByteIndex]:=0; // Set to zero if scale is too small
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize shr 1]))^:=0; // Scale and curve both zero

  end else begin

   // Round up to next fp8 value to ensure dynamic range is not smaller than needed
   if Scale>0.0 then begin
    ScaleFP8:=ConvertFloat32ToFP8E5M2(Scale);
    ScaleRounded:=ConvertFP8E5M2ToFloat32(ScaleFP8);
    // If rounded value is less than original and incrementing doesn't overflow to NaN/Inf
    if (ScaleRounded<Scale) and (ScaleFP8<255) then begin
     ScaleUp:=ConvertFP8E5M2ToFloat32(ScaleFP8+1);
     // Check if ScaleUp is finite: exponent bits ($7f800000) must not be all 1s
     if (TPasLLMUInt32(pointer(@ScaleUp)^) and TPasLLMUInt32($7f800000))<>TPasLLMUInt32($7f800000) then begin
      Scale:=ScaleUp;
     end else begin
      Scale:=ScaleRounded;
     end;
    end else begin
     Scale:=ScaleRounded;
    end;
   end;

   // Automatic curve selection per group
   LowCurve:=-1.0;
   HighCurve:=1.0;

   // Initial best = neutral curve
   BestCurve:=0.0;
   BestError:=GroupReconstructionErrorQ42NL(XGroup,Scale,0.0);

   // Endpoint left
   ErrorLeft:=GroupReconstructionErrorQ42NL(XGroup,Scale,LowCurve);
   if ErrorLeft<BestError then begin
    BestError:=ErrorLeft;
    BestCurve:=LowCurve;
   end;

   // Endpoint right
   ErrorRight:=GroupReconstructionErrorQ42NL(XGroup,Scale,HighCurve);
   if ErrorRight<BestError then begin
    BestError:=ErrorRight;
    BestCurve:=HighCurve;
   end;

   // Bisection iterations
   for Index:=1 to MaxBisectionIterations do begin
    MidCurveCandidate:=(LowCurve+HighCurve)*0.5;
    CurveCandidateStep:=(HighCurve-LowCurve)*0.25;
    if CurveCandidateStep<1e-4 then begin
     CurveCandidateStep:=1e-4;
    end;
    LowCurveCandidate:=MidCurveCandidate-CurveCandidateStep;
    HighCurveCandidate:=MidCurveCandidate+CurveCandidateStep;
    if LowCurveCandidate<-1.0 then begin
     LowCurveCandidate:=-1.0;
    end else if HighCurveCandidate>1.0 then begin
     HighCurveCandidate:=1.0;
    end;
    ErrorLeft:=GroupReconstructionErrorQ42NL(XGroup,Scale,LowCurveCandidate);
    ErrorRight:=GroupReconstructionErrorQ42NL(XGroup,Scale,HighCurveCandidate);
    ErrorMid:=GroupReconstructionErrorQ42NL(XGroup,Scale,MidCurveCandidate);
    if ErrorMid<BestError then begin
     BestError:=ErrorMid;
     BestCurve:=MidCurveCandidate;
    end;
    if ErrorLeft<ErrorRight then begin
     HighCurve:=MidCurveCandidate;
    end else begin
     LowCurve:=MidCurveCandidate;
    end;
   end;

   // Clamp chosen curve (paranoia)
   Curve:=BestCurve;
   if Curve<-1.0 then begin
    Curve:=-1.0;
   end else if Curve>1.0 then begin
    Curve:=1.0;
   end;

   // Final quantization with best curve
   for ByteIndex:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[ByteIndex]:=(EncodeQ42NLValueNibble(XGroup^[(ByteIndex*2)+0]/Scale,Curve) shl 0) or
                        (EncodeQ42NLValueNibble(XGroup^[(ByteIndex*2)+1]/Scale,Curve) shl 4);
   end;

   // Store scale (FP8E5M2) and curve (signed int8)
   PPasLLMUInt8(Pointer(@QGroup[GroupSize shr 1]))^:=ConvertFloat32ToFP8E5M2(Scale);
   PPasLLMInt8(Pointer(@QGroup[(GroupSize shr 1)+1]))^:=TPasLLMInt8(round(Curve*127.0));

  end;

 end;

end;

{$ifdef cpuamd64}
procedure AMD64QuantizeQ43NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
{$ifdef fpc}{$push}{$codealign recordmin=16}{$codealign constmin=16}{$codealign varmin=16}{$codealign localmin=16}{$endif}
type TAlign16xUInt8=record
      Values:array[0..15] of TPasLLMUInt8;
     end {$ifndef fpc}align 16{$endif};
const LCPI0_0:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      LCPI0_1:TPasLLMUInt32=TPasLLMUInt32($358637bd);
      LCPI0_2:TPasLLMUInt32=TPasLLMUInt32($3f800000);
      LCPI0_3:TPasLLMUInt32=TPasLLMUInt32($bf800000);
      LCPI0_4:TPasLLMUInt32=TPasLLMUInt32($3e124925);
      LCPI0_5:TPasLLMUInt32=TPasLLMUInt32($7f800000);
      LCPI0_6:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      LCPI0_7:TPasLLMUInt32=TPasLLMUInt32($40800000);
      LCPI0_8:TPasLLMUInt32=TPasLLMUInt32($40000000);
      LCPI0_9:TPasLLMUInt32=TPasLLMUInt32($c0400000);
      LCPI0_10:TPasLLMUInt32=TPasLLMUInt32($bf000000); 
      LCPI0_11:TPasLLMUInt32=TPasLLMUInt32($00800000); 
      LCPI0_12:TPasLLMUInt32=TPasLLMUInt32($3f000000); 
      LCPI0_13:TPasLLMUInt32=TPasLLMUInt32($80000000); 
      LCPI0_14:TPasLLMUInt32=TPasLLMUInt32($40e00000); 
      LCPI0_15:TPasLLMUInt32=TPasLLMUInt32($3effffff); 
      LCPI0_16:TAlign16xUInt8=(Values:(249,249,249,249,249,249,249,249,0,0,0,0,0,0,0,0));    
      LCPI0_17:TAlign16xUInt8=(Values:(7,7,7,7,7,7,7,7,0,0,0,0,0,0,0,0));
      LCPI0_18:TAlign16xUInt8=(Values:(15,15,15,15,15,15,15,15,15,15,15,15,15,15,15,15));
      LCPI0_19:TAlign16xUInt8=(Values:(8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8));
      LCPI0_22:TAlign16xUInt8=(Values:(0,2,4,6,8,10,12,14,0,0,0,0,0,0,0,0));
      LCPI0_23:TAlign16xUInt8=(Values:(1,3,5,7,9,11,13,15,0,0,0,0,0,0,0,0));
{$ifdef fpc}{$pop}{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  cmp r8d, 32
  jl @LBB0_17
  push rsi
  push rdi
  push rbp
  push rbx
  sub rsp, 760
  vmovaps dqword ptr [rsp + 736], xmm15
  vmovaps dqword ptr [rsp + 720], xmm14
  vmovaps dqword ptr [rsp + 704], xmm13
  vmovdqa dqword ptr [rsp + 688], xmm12
  vmovaps dqword ptr [rsp + 672], xmm11
  vmovaps dqword ptr [rsp + 656], xmm10
  vmovaps dqword ptr [rsp + 640], xmm9
  vmovaps dqword ptr [rsp + 624], xmm8
  vmovaps dqword ptr [rsp + 608], xmm7
  vmovaps dqword ptr [rsp + 592], xmm6
  shr r8d, 5
  xor eax, eax
  vbroadcastss xmm4, dword ptr [rip + LCPI0_0]
  vxorps xmm6, xmm6, xmm6
  vbroadcastss ymm9, dword ptr [rip + LCPI0_2]
  vxorps xmm10, xmm10, xmm10
  mov r9, rcx
  vmovdqu xmm15, dqword ptr [rip + LCPI0_17]
  vbroadcastss ymm8, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm14, dword ptr [rip + LCPI0_0]
  jmp @LBB0_2
@LBB0_14:
  vmovdqu xmm2, dqword ptr [rip + LCPI0_18]
  vpand xmm0, xmm2, dqword ptr [rsp + 32]
  vmovdqu xmm3, dqword ptr [rip + LCPI0_19]
  vpxor xmm0, xmm0, xmm3
  vmovq xmm4, qword ptr [rip + LCPI0_22]
  vpshufb xmm1, xmm0, xmm4
  vmovq xmm5, qword ptr [rip + LCPI0_23]
  vpshufb xmm0, xmm0, xmm5
  vpsllw xmm0, xmm0, 4
  vpand xmm2, xmm2, dqword ptr [rsp + 48]
  vpxor xmm2, xmm2, xmm3
  vpshufb xmm3, xmm2, xmm4
  vpunpcklqdq xmm1, xmm1, xmm3
  vpshufb xmm2, xmm2, xmm5
  vpsllw xmm2, xmm2, 4
  vpunpcklqdq xmm0, xmm0, xmm2
  vpor xmm0, xmm0, xmm1
  vmovdqu dqword ptr [rdx + r10], xmm0
  vmovdqa xmm0, dqword ptr [rsp + 16]
  vpextrw word ptr [rdx + r10 + 16], xmm0, 0
  add r11b, -127
  mov byte ptr [rdx + r10 + 18], r11b
  vbroadcastss xmm4, dword ptr [rip + LCPI0_0]
  vxorps xmm6, xmm6, xmm6
  inc rax
  sub r9, -128
  cmp rax, r8
  je @LBB0_16
@LBB0_2:
  mov r10, rax
  shl r10, 7
  vmovss xmm0, dword ptr [rcx + r10]
  vmovss xmm1, dword ptr [rcx + r10 + 4]
  vmovss xmm2, dword ptr [rcx + r10 + 8]
  vmovss xmm3, dword ptr [rcx + r10 + 12]
  vandps xmm0, xmm0, xmm4
  vmaxss xmm0, xmm0, xmm6
  vandps xmm1, xmm1, xmm4
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmaxss xmm0, xmm1, xmm0
  vandps xmm1, xmm3, xmm4
  vmovss xmm2, dword ptr [rcx + r10 + 16]
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 20]
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmaxss xmm0, xmm1, xmm0
  vmovss xmm1, dword ptr [rcx + r10 + 24]
  vandps xmm1, xmm1, xmm4
  vmovss xmm2, dword ptr [rcx + r10 + 28]
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 32]
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 36]
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmaxss xmm0, xmm1, xmm0
  vmovss xmm1, dword ptr [rcx + r10 + 40]
  vandps xmm1, xmm1, xmm4
  vmovss xmm2, dword ptr [rcx + r10 + 44]
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 48]
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 52]
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 56]
  vandps xmm2, xmm2, xmm4
  vmaxss xmm1, xmm2, xmm1
  vmaxss xmm1, xmm1, xmm0
  vmovss xmm0, dword ptr [rcx + r10 + 60]
  vandps xmm2, xmm0, xmm4
  vmovss xmm0, dword ptr [rcx + r10 + 64]
  vandps xmm3, xmm0, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 68]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 72]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 76]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 80]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 84]
  vandps xmm2, xmm2, xmm4
  vmovss xmm3, dword ptr [rcx + r10 + 88]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 92]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 96]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 100]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 104]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 108]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmaxss xmm1, xmm2, xmm1
  vmovss xmm2, dword ptr [rcx + r10 + 112]
  vandps xmm2, xmm2, xmm4
  vmovss xmm3, dword ptr [rcx + r10 + 116]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 120]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmovss xmm3, dword ptr [rcx + r10 + 124]
  vandps xmm3, xmm3, xmm4
  vmaxss xmm2, xmm3, xmm2
  vmaxss xmm1, xmm2, xmm1
  vucomiss xmm1, xmm6
  vxorps xmm3, xmm3, xmm3
  jbe @LBB0_6
{$ifdef fpc}
  vcvtps2ph xmm3, xmm1, 4
{$else}
  db $c4,$e3,$79,$1d,$cb,$04
{$endif}
  vcvtph2ps xmm2, xmm3
  vucomiss xmm1, xmm2
  jbe @LBB0_6
  vpextrw r10d, xmm3, 0
  inc r10d
  mov r11d, r10d
  and r11d, 32767
  cmp r11d, 31744
  jge @LBB0_6
  vpinsrw xmm3, xmm0, r10d, 0
@LBB0_6:
  vcvtph2ps xmm1, xmm3
  lea r10, [rax + 8*rax]
  lea r10, [rax + 2*r10]
  vucomiss xmm1, dword ptr [rip + LCPI0_1]
  jbe @LBB0_7
  vmovaps dqword ptr [rsp + 16], xmm3
  mov r11, rax
  shl r11, 5
  vmovss xmm2, dword ptr [rip + LCPI0_2]
  vdivss xmm2, xmm2, xmm1
  vbroadcastss ymm2, xmm2
  vmulps ymm3, ymm2, yword ptr [rcx + 4*r11]
  vbroadcastss ymm4, dword ptr [rip + LCPI0_3]
  vmaxps ymm3, ymm3, ymm4
  vminps ymm3, ymm9, ymm3
  vmovups yword ptr [rsp + 464], ymm3
  vmulps ymm3, ymm2, yword ptr [rcx + 4*r11 + 32]
  vmaxps ymm3, ymm3, ymm4
  vminps ymm3, ymm9, ymm3
  vmovups yword ptr [rsp + 496], ymm3
  vinsertps xmm0, xmm0, dword ptr [rcx + 4*r11 + 68], 16
  vinsertf128 ymm0, ymm0, dqword ptr [rcx + 4*r11 + 80], 1
  vmovddup xmm3, qword ptr [rcx + 4*r11 + 72]
  vblendps ymm0, ymm0, ymm3, 12
  vmulps ymm0, ymm0, ymm2
  vmaxps ymm0, ymm0, ymm4
  vminps ymm0, ymm9, ymm0
  vmovups yword ptr [rsp + 528], ymm0
  vmulps ymm0, ymm2, yword ptr [rcx + 4*r11 + 96]
  vmaxps ymm0, ymm0, ymm4
  vminps ymm0, ymm9, ymm0
  vmovups yword ptr [rsp + 560], ymm0
  vmulss xmm0, xmm1, dword ptr [rip + LCPI0_4]
  vbroadcastss ymm11, xmm0
  xor esi, esi
  xor r11d, r11d
  vmovss xmm0, dword ptr [rip + LCPI0_5]
  vmovss dword ptr [rsp + 12], xmm0
  vmovups yword ptr [rsp + 208], ymm11
  jmp @LBB0_9
@LBB0_13:
  inc esi
  cmp esi, 255
  je @LBB0_14
@LBB0_9:
  vcvtsi2ss xmm0, xmm14, esi
  vmulss xmm0, xmm0, dword ptr [rip + LCPI0_6]
  vmovss xmm3, dword ptr [rip + LCPI0_3]
  vaddss xmm2, xmm0, xmm3
  vmulss xmm1, xmm2, dword ptr [rip + LCPI0_7]
  vmovss xmm4, dword ptr [rip + LCPI0_8]
  vsubss xmm0, xmm4, xmm0
  vucomiss xmm2, xmm3
  seta dil
  vmulss xmm4, xmm0, xmm0
  vmovss xmm7, dword ptr [rip + LCPI0_2]
  vucomiss xmm2, xmm7
  setb bl
  vbroadcastss ymm5, xmm2
  vbroadcastss xmm3, dword ptr [rip + LCPI0_0]
  vmovups yword ptr [rsp + 368], ymm5
  vandps xmm3, xmm5, xmm3
  vucomiss xmm3, dword ptr [rip + LCPI0_1]
  setb bpl
  vmovd xmm3, edi
  vpbroadcastb xmm5, xmm3
  vmovd xmm3, ebx
  vpbroadcastb xmm6, xmm3
  vmovd xmm3, ebp
  vpbroadcastb xmm3, xmm3
  vbroadcastss ymm0, xmm0
  vmovups yword ptr [rsp + 336], ymm0
  vbroadcastss ymm0, xmm4
  vmovups yword ptr [rsp + 304], ymm0
  vbroadcastss ymm0, xmm1
  vmovups yword ptr [rsp + 272], ymm0
  vpor xmm0, xmm3, xmm6
  vmovdqa dqword ptr [rsp + 112], xmm0
  vmovdqa dqword ptr [rsp + 128], xmm3
  vpandn xmm1, xmm3, xmm6
  vpandn xmm0, xmm5, xmm1
  vmovdqa dqword ptr [rsp + 80], xmm0
  vdivss xmm0, xmm7, xmm2
  vbroadcastss ymm0, xmm0
  vmovups yword ptr [rsp + 240], ymm0
  vmovdqa dqword ptr [rsp + 144], xmm5
  vmovdqa dqword ptr [rsp + 96], xmm1
  vpand xmm0, xmm1, xmm5
  vmovdqa dqword ptr [rsp + 64], xmm0
  vpxor xmm1, xmm1, xmm1
  xor edi, edi
@LBB0_10:
  vmovdqu yword ptr [rsp + 432], ymm1
  vmovups ymm0, yword ptr [rsp + 4*rdi + 464]
  vmovups yword ptr [rsp + 400], ymm0
  vandps ymm6, ymm14, ymm0
  vmaxps ymm0, ymm10, ymm6
  vrsqrtps ymm7, ymm0
  vpxor xmm5, xmm5, xmm5
  vmulps ymm10, ymm0, ymm7
  vbroadcastss ymm13, dword ptr [rip + LCPI0_9]
  vfmadd213ps ymm7, ymm10, ymm13
  vbroadcastss ymm11, dword ptr [rip + LCPI0_10]
  vmulps ymm10, ymm10, ymm11
  vmulps ymm7, ymm10, ymm7
  vandps ymm0, ymm14, ymm0
  vbroadcastss ymm2, dword ptr [rip + LCPI0_11]
  vcmpleps ymm0, ymm2, ymm0
  vandps ymm0, ymm0, ymm7
  vcmpleps ymm7, ymm0, ymm9
  vextractf128 xmm10, ymm7, 1
  vpackssdw xmm1, xmm7, xmm10
  vmovdqa dqword ptr [rsp + 160], xmm1
  vsubps ymm7, ymm9, ymm6
  vmaxps ymm7, ymm7, ymm5
  vrsqrtps ymm10, ymm7
  vmulps ymm12, ymm10, ymm7
  vfmadd213ps ymm10, ymm12, ymm13
  vmulps ymm12, ymm12, ymm11
  vmulps ymm10, ymm12, ymm10
  vandps ymm7, ymm14, ymm7
  vcmpleps ymm7, ymm2, ymm7
  vandps ymm7, ymm10, ymm7
  vsubps ymm10, ymm9, ymm7
  vcmpltps ymm7, ymm10, ymm5
  vextractf128 xmm12, ymm7, 1
  vpackssdw xmm7, xmm7, xmm12
  vcmpltps ymm12, ymm9, ymm10
  vmovaps ymm3, ymm9
  vextractf128 xmm9, ymm12, 1
  vpackssdw xmm12, xmm12, xmm9
  vpmovzxwd ymm9, dqword ptr [rsp + 128]
  vpslld ymm9, ymm9, 31
  vblendvps ymm9, ymm0, ymm6, ymm9
  vmovups ymm0, yword ptr [rsp + 272]
  vfmadd213ps ymm6, ymm0, yword ptr [rsp + 304]
  vmaxps ymm0, ymm6, ymm5
  vrsqrtps ymm6, ymm0
  vmovdqa xmm2, dqword ptr [rsp + 80]
  vpandn xmm1, xmm7, xmm2
  vpand xmm4, xmm12, xmm1
  vmovaps ymm1, ymm8
  vmovdqa xmm8, xmm15
  vmulps ymm15, ymm0, ymm6
  vfmadd213ps ymm6, ymm15, ymm13
  vmulps ymm15, ymm15, ymm11
  vmulps ymm6, ymm15, ymm6
  vandps ymm0, ymm14, ymm0
  vbroadcastss ymm11, dword ptr [rip + LCPI0_11]
  vcmpleps ymm0, ymm11, ymm0
  vandps ymm0, ymm0, ymm6
  vmovups ymm13, yword ptr [rsp + 336]
  vsubps ymm0, ymm0, ymm13
  vbroadcastss ymm6, dword ptr [rip + LCPI0_12]
  vmulps ymm0, ymm0, ymm6
  vmulps ymm0, ymm0, yword ptr [rsp + 240]
  vcmpltps ymm6, ymm0, ymm5
  vextractf128 xmm15, ymm6, 1
  vpackssdw xmm6, xmm6, xmm15
  vpor xmm15, xmm7, dqword ptr [rsp + 144]
  vpor xmm12, xmm15, xmm12
  vmovdqa xmm15, xmm8
  vmovaps ymm8, ymm1
  vmovdqa xmm1, dqword ptr [rsp + 160]
  vpor xmm11, xmm1, dqword ptr [rsp + 112]
  vpmovzxwd ymm11, xmm11
  vpslld ymm11, ymm11, 31
  vblendvps ymm9, ymm3, ymm9, ymm11
  vmovups ymm11, yword ptr [rsp + 208]
  vbroadcastss ymm5, dword ptr [rip + LCPI0_14]
  vpand xmm7, xmm2, xmm7
  vpmovzxwd ymm7, xmm7
  vpslld ymm7, ymm7, 31
  vpsrad ymm7, ymm7, 31
  vpandn ymm7, ymm7, ymm9
  vpandn xmm9, xmm12, dqword ptr [rsp + 96]
  vmovdqu xmm12, dqword ptr [rip + LCPI0_16]
  vpmovzxwd ymm9, xmm9
  vpslld ymm9, ymm9, 31
  vblendvps ymm7, ymm7, ymm10, ymm9
  vcmpltps ymm9, ymm3, ymm0
  vextractf128 xmm10, ymm9, 1
  vpackssdw xmm9, xmm9, xmm10
  vxorps xmm10, xmm10, xmm10
  vpmovzxwd ymm1, xmm4
  vpslld ymm1, ymm1, 31
  vblendvps ymm1, ymm7, ymm3, ymm1
  vmovdqa xmm2, dqword ptr [rsp + 64]
  vpand xmm7, xmm2, xmm6
  vpmovzxwd ymm7, xmm7
  vpslld ymm7, ymm7, 31
  vpsrad ymm7, ymm7, 31
  vpandn ymm1, ymm7, ymm1
  vpor xmm7, xmm9, xmm6
  vpandn xmm7, xmm7, xmm2
  vpmovzxwd ymm7, xmm7
  vpslld ymm7, ymm7, 31
  vblendvps ymm0, ymm1, ymm0, ymm7
  vpandn xmm1, xmm6, xmm2
  vpand xmm1, xmm9, xmm1
  vmovaps ymm9, ymm3
  vpmovzxwd ymm1, xmm1
  vpslld ymm1, ymm1, 31
  vblendvps ymm0, ymm0, ymm3, ymm1
  vcmpleps ymm1, ymm10, yword ptr [rsp + 400]
  vbroadcastss ymm2, dword ptr [rip + LCPI0_13]
  vxorps ymm6, ymm0, ymm2
  vblendvps ymm0, ymm6, ymm0, ymm1
  vmulps ymm0, ymm0, ymm5
  vandps ymm1, ymm0, ymm2
  vbroadcastss ymm2, dword ptr [rip + LCPI0_15]
  vorps ymm1, ymm1, ymm2
  vaddps ymm0, ymm0, ymm1
  vroundps ymm0, ymm0, 11
  vcvttps2dq ymm0, ymm0
  vextracti128 xmm1, ymm0, 1
  vpackssdw xmm0, xmm0, xmm1
  vpacksswb xmm0, xmm0, xmm0
  vpmaxsb xmm0, xmm0, xmm12
  vpminsb xmm0, xmm0, xmm15
  vmovq qword ptr [rsp + rdi + 176], xmm0
  vpmovsxbd ymm0, xmm0
  vcvtdq2ps ymm0, ymm0
  vmulps ymm1, ymm8, ymm0
  vandps ymm1, ymm14, ymm1
  vfmadd132ps ymm1, ymm13, yword ptr [rsp + 368]
  vmulps ymm0, ymm11, ymm0
  vfnmadd213ps ymm0, ymm1, yword ptr [r9 + 4*rdi]
  vmovups ymm1, yword ptr [rsp + 432]
  vfmadd231ps ymm1, ymm0, ymm0
  add rdi, 8
  cmp rdi, 32
  jne @LBB0_10
  vextractf128 xmm0, ymm1, 1
  vaddps xmm0, xmm1, xmm0
  vshufpd xmm1, xmm0, xmm0, 1
  vaddps xmm0, xmm0, xmm1
  vmovshdup xmm1, xmm0
  vaddss xmm0, xmm0, xmm1
  vucomiss xmm0, dword ptr [rsp + 12]
  jae @LBB0_13
  vmovaps xmm1, dqword ptr [rsp + 176]
  vmovaps dqword ptr [rsp + 32], xmm1
  vmovaps xmm1, dqword ptr [rsp + 192]
  vmovaps dqword ptr [rsp + 48], xmm1
  vmovss dword ptr [rsp + 12], xmm0
  mov r11d, esi
  jmp @LBB0_13
@LBB0_7:
  vpxor xmm0, xmm0, xmm0
  vmovdqu dqword ptr [rdx + r10], xmm0
  vpxor xmm0, xmm0, xmm0
  vpextrw word ptr [rdx + r10 + 16], xmm0, 0
  mov byte ptr [rdx + r10 + 18], 0
  inc rax
  sub r9, -128
  cmp rax, r8
  jne @LBB0_2
@LBB0_16:
  vmovaps xmm6, dqword ptr [rsp + 592]
  vmovaps xmm7, dqword ptr [rsp + 608]
  vmovaps xmm8, dqword ptr [rsp + 624]
  vmovaps xmm9, dqword ptr [rsp + 640]
  vmovaps xmm10, dqword ptr [rsp + 656]
  vmovaps xmm11, dqword ptr [rsp + 672]
  vmovaps xmm12, dqword ptr [rsp + 688]
  vmovaps xmm13, dqword ptr [rsp + 704]
  vmovaps xmm14, dqword ptr [rsp + 720]
  vmovaps xmm15, dqword ptr [rsp + 736]
  add rsp, 760
  pop rbx
  pop rbp
  pop rdi
  pop rsi
@LBB0_17:
  vzeroupper
end;
{$endif}     

function GroupReconstructionErrorQ43NL(const XGroup:PPasLLMFloatArray;const aScale,aCurve:TPasLLMFloat):TPasLLMFloat;
const GroupSize=32;
var Index:TPasLLMInt32;
    InvScale,x:TPasLLMFloat;
begin
 result:=0.0;
 InvScale:=1.0/aScale;
 for Index:=0 to GroupSize-1 do begin
  x:=XGroup^[Index];
  result:=result+sqr(x-(DecodeQ43NLValueNibble(EncodeQ43NLValueNibble(x*InvScale,aCurve),aCurve)*aScale));
 end;
end;

procedure PascalQuantizeQ43NL(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
      MaxBisectionIterations=12; // number of curve search iterations per group
var CountGroups,GroupIndex,BaseIndex,Index,ByteIndex:TPasLLMInt32;
    XGroup:PPasLLMFloatArray;
    QGroup:PPasLLMUInt8Array;
    Value,MaxValue,Scale,ScaleRounded,ScaleUp,Curve,LowCurve,HighCurve,
    MidCurveCandidate,LowCurveCandidate,HighCurveCandidate,CurveCandidateStep,ErrorLeft,ErrorRight,ErrorMid,
    BestCurve,BestError:TPasLLMFloat;
    ScaleFP16:TPasLLMUInt16;
begin

 CountGroups:=Count div GroupSize; // Number of groups

 for GroupIndex:=0 to CountGroups-1 do begin

  BaseIndex:=GroupIndex*GroupSize; // Calculate the base index for the current group
  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[BaseIndex]); // Pointer to the current group in x
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*((GroupSize shr 1)+3)]); // Pointer to the current group in q

  // Find the max absolute value in the current group
  MaxValue:=0.0;
  for Index:=0 to GroupSize-1 do begin
   Value:=abs(XGroup^[Index]);
   if MaxValue<Value then begin
    MaxValue:=Value;
   end;
  end;

  // Calculate the scaling factor
  Scale:=MaxValue;

  if Scale<1e-6 then begin

  // If the scale is too small, set all values to zero
   for ByteIndex:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[ByteIndex]:=0; // Set to zero if scale is too small
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize shr 1]))^:=0; // Scale and curve both zero
   PPasLLMUInt8(Pointer(@QGroup[(GroupSize shr 1)+2]))^:=0; // Scale and curve both zero

  end else begin

   // Round up to next fp16 value to ensure dynamic range is not smaller than needed
   if Scale>0.0 then begin
    ScaleFP16:=ConvertFloat32ToFloat16(Scale);
    ScaleRounded:=ConvertFloat32ToFloat16(ScaleFP16);
    // If rounded value is less than original and incrementing doesn't overflow to NaN/Inf
    if (ScaleRounded<Scale) and (ScaleFP16<65535) then begin
     ScaleUp:=ConvertFloat16ToFloat32(ScaleFP16+1);
     // Check if ScaleUp is finite: exponent bits ($7f800000) must not be all 1s
     if (TPasLLMUInt32(pointer(@ScaleUp)^) and TPasLLMUInt32($7f800000))<>TPasLLMUInt32($7f800000) then begin
      Scale:=ScaleUp;
     end else begin
      Scale:=ScaleRounded;
     end;
    end else begin
     Scale:=ScaleRounded;
    end;
   end;

   // Automatic curve selection per group
   LowCurve:=-1.0;
   HighCurve:=1.0;

   // Initial best = neutral curve
   BestCurve:=0.0;
   BestError:=GroupReconstructionErrorQ43NL(XGroup,Scale,0.0);

   // Endpoint left
   ErrorLeft:=GroupReconstructionErrorQ43NL(XGroup,Scale,LowCurve);
   if ErrorLeft<BestError then begin
    BestError:=ErrorLeft;
    BestCurve:=LowCurve;
   end;

   // Endpoint right
   ErrorRight:=GroupReconstructionErrorQ43NL(XGroup,Scale,HighCurve);
   if ErrorRight<BestError then begin
    BestError:=ErrorRight;
    BestCurve:=HighCurve;
   end;

   // Bisection iterations
   for Index:=1 to MaxBisectionIterations do begin
    MidCurveCandidate:=(LowCurve+HighCurve)*0.5;
    CurveCandidateStep:=(HighCurve-LowCurve)*0.25;
    if CurveCandidateStep<1e-4 then begin
     CurveCandidateStep:=1e-4;
    end;
    LowCurveCandidate:=MidCurveCandidate-CurveCandidateStep;
    HighCurveCandidate:=MidCurveCandidate+CurveCandidateStep;
    if LowCurveCandidate<-1.0 then begin
     LowCurveCandidate:=-1.0;
    end else if HighCurveCandidate>1.0 then begin
     HighCurveCandidate:=1.0;
    end;
    ErrorLeft:=GroupReconstructionErrorQ43NL(XGroup,Scale,LowCurveCandidate);
    ErrorRight:=GroupReconstructionErrorQ43NL(XGroup,Scale,HighCurveCandidate);
    ErrorMid:=GroupReconstructionErrorQ43NL(XGroup,Scale,MidCurveCandidate);
    if ErrorMid<BestError then begin
     BestError:=ErrorMid;
     BestCurve:=MidCurveCandidate;
    end;
    if ErrorLeft<ErrorRight then begin
     HighCurve:=MidCurveCandidate;
    end else begin
     LowCurve:=MidCurveCandidate;
    end;
   end;

   // Clamp chosen curve (paranoia)
   Curve:=BestCurve;
   if Curve<-1.0 then begin
    Curve:=-1.0;
   end else if Curve>1.0 then begin
    Curve:=1.0;
   end;

   // Final quantization with best curve
   for ByteIndex:=0 to (GroupSize shr 1)-1 do begin
    QGroup^[ByteIndex]:=(EncodeQ43NLValueNibble(XGroup^[(ByteIndex*2)+0]/Scale,Curve) shl 0) or
                        (EncodeQ43NLValueNibble(XGroup^[(ByteIndex*2)+1]/Scale,Curve) shl 4);
   end;

   // Store scale (FP16) and curve (signed int8)
   PPasLLMUInt16(Pointer(@QGroup[GroupSize shr 1]))^:=ConvertFloat32ToFloat16(Scale);
   PPasLLMInt8(Pointer(@QGroup[(GroupSize shr 1)+2]))^:=TPasLLMInt8(round(Curve*127.0));

  end;

 end;

end;

{$ifdef cpuamd64}
procedure AMD64ClearNaNs(const aX:Pointer;const aCount:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
 test edx,edx
 jle @Exit
 sub edx,1
 shr edx,3
 sal rdx,5
 lea rax,[rcx+rdx+32]
@Loop:
 vmovups ymm0,yword ptr [rcx]
 vcmpps ymm1,ymm0,ymm0,7
 vpsrad ymm1,ymm1,31
 vandps ymm0,ymm0,ymm1
 vmovups yword ptr [rcx],ymm0
 add rcx,32
 cmp rax,rcx
 jne @Loop
 vzeroupper
@Exit:
end;
{$endif}

procedure PascalClearNaNs(const aX:Pointer;const aCount:TPasLLMInt32);
var Index:TPasLLMInt32;
    Value:PPasLLMUInt32;
    Casted:TPasLLMUInt32;
begin
 Value:=aX;
 for Index:=0 to aCount-1 do begin
  Casted:=PPasLLMUInt32(Value)^;
  if ((Casted and $7f800000)=$7f800000) and ((Casted and $007fffff)<>0) then begin
   PPasLLMUInt32(Value)^:=0;
  end;
  inc(Value);
 end;
end;

procedure ClearNaNs(const aX:Pointer;const aCount:TPasLLMInt32);
begin
 if aCount>0 then begin
 {$if defined(cpuamd64)}
  if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
   AMD64ClearNaNs(aX,aCount);
   if (aCount and 7)<>0 then begin
    PascalClearNaNs(@PPasLLMFloatArray(aX)^[aCount and not 7],aCount and 7);
   end;
  end else{$ifend}begin
   PascalClearNaNs(aX,aCount);
  end;
 end;
end;

{$ifdef cpuamd64}
procedure AMD64QuantizeQ80(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
const AbsoluteBitMask:TPasLLMUInt32=TPasLLMUInt32($7fffffff);
      OneOver127:TPasLLMUInt32=TPasLLMUInt32($3c010204);
      OneDotNullMinusE6:TPasLLMUInt32=TPasLLMUInt32($358637bd);
      Value127:TPasLLMUInt32=TPasLLMUInt32($42fe0000);
      Shuffles:array[0..7] of TPasLLMUInt32=(0,4,1,5,2,6,3,7);
asm
{$ifndef fpc}
 .noframe
{$endif}
  lea eax, [r8 + 31]
  test r8d, r8d
  cmovns eax, r8d
  cmp r8d, 32
  jl @Exit
  sub rsp, 104
  vmovaps dqword ptr [rsp + 80], xmm11
  vmovaps dqword ptr [rsp + 64], xmm10
  vmovaps dqword ptr [rsp + 48], xmm9
  vmovaps dqword ptr [rsp + 32], xmm8
  vmovapd dqword ptr [rsp + 16], xmm7
  vmovdqa dqword ptr [rsp], xmm6
  sar eax, 5
  vbroadcastss ymm0, dword ptr [rip + AbsoluteBitMask]
  vmovss xmm1, dword ptr [rip + OneOver127]
  vmovss xmm2, dword ptr [rip + OneDotNullMinusE6]
  vmovss xmm3, dword ptr [rip + Value127]
  vmovdqu ymm4, yword ptr [rip + Shuffles]
  jmp @LoopStart
@LoopQuantize:
  vbroadcastss ymm10, xmm11
  vmulps ymm5, ymm10, ymm5
  vmulps ymm6, ymm10, ymm6
  vmulps ymm7, ymm10, ymm7
  vmulps ymm8, ymm10, ymm8
  vroundps ymm5, ymm5, 0
  vroundps ymm6, ymm6, 0
  vroundps ymm7, ymm7, 0
  vroundps ymm8, ymm8, 0
  vcvtps2dq ymm5, ymm5
  vcvtps2dq ymm6, ymm6
  vpackssdw ymm5, ymm5, ymm6
  vcvtps2dq ymm6, ymm7
  vcvtps2dq ymm7, ymm8
  vpackssdw ymm6, ymm6, ymm7
  vpacksswb ymm5, ymm5, ymm6
  vpermd ymm6, ymm4, ymm5
{$ifdef fpc}
  vcvtps2ph xmm5, xmm9, 4
{$else}
  db $c4,$63,$79,$1d,$cd,$04
{$endif}
@LoopStoreResult:
  vmovdqu yword ptr [rdx], ymm6
  vpextrw word ptr [rdx + 32], xmm5, 0
  add rdx, 34
  sub rcx, -128
  dec eax
  je @LoopExit
@LoopStart:
  vmovups ymm5, yword ptr [rcx]
  vmovups ymm6, yword ptr [rcx + 32]
  vmovups ymm7, yword ptr [rcx + 64]
  vmovups ymm8, yword ptr [rcx + 96]
  vandps ymm9, ymm5, ymm0
  vandps ymm10, ymm6, ymm0
  vmaxps ymm9, ymm9, ymm10
  vandps ymm10, ymm7, ymm0
  vandps ymm11, ymm8, ymm0
  vmaxps ymm10, ymm10, ymm11
  vmaxps ymm9, ymm9, ymm10
  vextractf128 xmm10, ymm9, 1
  vmaxps xmm9, xmm10, xmm9
  vshufpd xmm10, xmm9, xmm9, 3
  vmaxps xmm9, xmm9, xmm10
  vmovshdup xmm10, xmm9
  vmaxss xmm10, xmm9, xmm10
  vmulss xmm9, xmm10, xmm1
  vucomiss xmm9, xmm2
  jae @LoopScalarNotZero
@LoopScalarZero:
  vxorps xmm5, xmm5, xmm5
  vxorps xmm6, xmm6, xmm6
  jmp @LoopStoreResult
@LoopScalarNotZero:
  vxorps xmm11, xmm11, xmm11
  vucomiss xmm10, xmm11
  je @LoopQuantize
  vdivss xmm11, xmm3, xmm10
  jmp @LoopQuantize
@LoopExit:
  vmovaps xmm6, dqword ptr [rsp]
  vmovaps xmm7, dqword ptr [rsp + 16]
  vmovaps xmm8, dqword ptr [rsp + 32]
  vmovaps xmm9, dqword ptr [rsp + 48]
  vmovaps xmm10, dqword ptr [rsp + 64]
  vmovaps xmm11, dqword ptr [rsp + 80]
  add rsp, 104
@Exit:
  vzeroupper
end;
{$endif}

procedure PascalQuantizeQ80(const aX:Pointer;const aQ:Pointer;const Count:TPasLLMInt32); {$if defined(fpc) and defined(cpuamd64)}ms_abi_default;{$ifend}
const GroupSize=32; // Group size for quantization
      QMax=127.0; // Max value for int8_t
var CountGroups,GroupIndex,BaseIndex,Index:TPasLLMInt32;
    XGroup:PPasLLMFloatArray;
    QGroup:PPasLLMUInt8Array;
    Value,MaxValue,Scale:TPasLLMFloat;
begin

 CountGroups:=Count div GroupSize; // Number of groups

 for GroupIndex:=0 to CountGroups-1 do begin

  BaseIndex:=GroupIndex*GroupSize; // Calculate the base index for the current group

  XGroup:=Pointer(@PPasLLMFloatArray(aX)^[BaseIndex]); // Pointer to the current group in x

  MaxValue:=0.0; // Initialize the max value for this group
  for Index:=0 to GroupSize-1 do begin
   // Find the max absolute value in the current group
   Value:=abs(XGroup^[Index]);
   if MaxValue<Value then begin
    MaxValue:=Value;
   end;
  end;

  // Calculate the scaling factor
  Scale:=MaxValue/QMax;

  // Calculate and write the quantized values and the scaling factor
  QGroup:=Pointer(@PPasLLMUInt8Array(aQ)^[GroupIndex*(GroupSize+2)]); // Pointer to the current group in q
  if Scale<1e-6 then begin
   // If the scale is too small, set all values to zero
   for Index:=0 to GroupSize-1 do begin
    QGroup^[Index]:=0; // Set to zero if scale is too small
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize]))^:=0; // Set the scale factor to zero
  end else begin
   for Index:=0 to GroupSize-1 do begin
    QGroup^[Index]:=TPasLLMInt8(round(XGroup^[Index]/Scale)); // Round and clamp
   end;
   PPasLLMUInt16(Pointer(@QGroup[GroupSize]))^:=ConvertFloat32ToFloat16(Scale); // Store the scale factor in the last two bytes
  end;
 end;

end;

procedure PascalQuantizeF8E4M3(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  // Convert each float to FP8 E4M3 format
  PPasLLMUInt8Array(aQ)^[Index]:=ConvertFloat32ToFP8E4M3(PPasLLMFloatArray(aX)^[Index]);
 end;
end;

{$ifdef cpuamd64}
// Needs AVX2 and F16C
procedure AMD64QuantizeF8E5M2(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB0_18
  push rsi
  push rdi
  push rbx
  mov eax, r8d
  cmp r8d, 3
  jbe @LBB0_2
  lea r9, [rdx + rax]
  lea r10, [rcx + 4*rax]
  cmp rdx, r10
  setb r10b
  cmp rcx, r9
  setb r9b
  test r10b, r9b
  je @LBB0_8
@LBB0_2:
  xor esi, esi
@LBB0_3:
  mov rdi, rsi
  test al, 1
  je @LBB0_5
  vmovss xmm0, dword ptr [rcx + 4*rsi]
{$ifdef fpc}
  vcvtps2ph xmm0, xmm0, 4
{$else}
  db $c4,$e3,$79,$1d,$c0,$04
{$endif}
  vpextrw ebx, xmm0, 0
  mov byte ptr [rdx + rsi], bh
  mov rdi, rsi
  or rdi, 1
@LBB0_5:
  lea r8, [rax - 1]
  cmp rsi, r8
  je @LBB0_17
@LBB0_6:
  vmovss xmm0, dword ptr [rcx + 4*rdi]
{$ifdef fpc}
  vcvtps2ph xmm0, xmm0, 4
{$else}
  db $c4,$e3,$79,$1d,$c0,$04
{$endif}
  vpextrw ebx, xmm0, 0
  mov byte ptr [rdx + rdi], bh
  vmovss xmm0, dword ptr [rcx + 4*rdi + 4]
{$ifdef fpc}
  vcvtps2ph xmm0, xmm0, 4
{$else}
  db $c4,$e3,$79,$1d,$c0,$04
{$endif}
  vpextrw ebx, xmm0, 0
  mov byte ptr [rdx + rdi + 1], bh
  add rdi, 2
  cmp rax, rdi
  jne @LBB0_6
@LBB0_17:
  pop rbx
  pop rdi
  pop rsi
@LBB0_18:
  vzeroupper
  jmp @Exit
@LBB0_8:
  cmp r8d, 32
  jae @LBB0_10
  xor esi, esi
  jmp @LBB0_14
@LBB0_10:
  mov esi, eax
  and esi, 2147483616
  xor r8d, r8d
@LBB0_11:
  vmovups ymm0, yword ptr [rcx + 4*r8]
  vmovups ymm1, yword ptr [rcx + 4*r8 + 32]
{$ifdef fpc}
  vcvtps2ph xmm0, ymm0, 4
{$else}
  db $c4,$e3,$7d,$1d,$c0,$04
{$endif}
  vmovups ymm2, yword ptr [rcx + 4*r8 + 64]
{$ifdef fpc}
  vcvtps2ph xmm1, ymm1, 4
{$else}
  db $c4,$e3,$7d,$1d,$c9,$04
{$endif}
  vmovups ymm3, yword ptr [rcx + 4*r8 + 96]
{$ifdef fpc}
  vcvtps2ph xmm2, ymm2, 4
{$else}
  db $c4,$e3,$7d,$1d,$d2,$04
{$endif}
{$ifdef fpc}
  vcvtps2ph xmm3, ymm3, 4
{$else}
  db $c4,$e3,$7d,$1d,$db,$04
{$endif}
  vinserti128 ymm2, ymm2, xmm3, 1
  vpsrlw ymm2, ymm2, 8
  vinserti128 ymm0, ymm0, xmm1, 1
  vpsrlw ymm0, ymm0, 8
  vpackuswb ymm0, ymm0, ymm2
  vpermq ymm0, ymm0, 216
  vmovdqu yword ptr [rdx + r8], ymm0
  add r8, 32
  cmp rsi, r8
  jne @LBB0_11
  cmp esi, eax
  je @LBB0_17
  test al, 28
  je @LBB0_3
@LBB0_14:
  mov r8, rsi
  mov esi, eax
  and esi, 2147483644
@LBB0_15:
  vmovups xmm0, dqword ptr [rcx + 4*r8]
{$ifdef fpc}
  vcvtps2ph xmm0, xmm0, 4
{$else}
  db $c4,$e3,$79,$1d,$c0,$04
{$endif}
  vpsrlw xmm0, xmm0, 8
  vpackuswb xmm0, xmm0, xmm0
  vmovd dword ptr [rdx + r8], xmm0
  add r8, 4
  cmp rsi, r8
  jne @LBB0_15
  cmp esi, eax
  jne @LBB0_3
  jmp @LBB0_17
@Exit:
end;
{$endif}

procedure PascalQuantizeF8E5M2(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  // Convert each float to FP8 E5M2 format
  PPasLLMUInt8Array(aQ)^[Index]:=ConvertFloat32ToFP8E5M2(PPasLLMFloatArray(aX)^[Index]);
 end;
end;

{$ifdef cpuamd64}
// Needs AVX2
procedure AMD64QuantizeBF16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB0_13
  mov eax, r8d
  cmp r8d, 3
  ja @LBB0_3
  xor r8d, r8d
  jmp @LBB0_12
@LBB0_3:
  cmp r8d, 32
  jae @LBB0_5
  xor r8d, r8d
  jmp @LBB0_9
@LBB0_5:
  mov r8d, eax
  and r8d, 2147483616
  lea r9d, [rax + rax]
  and r9d, -64
  xor r10d, r10d
@LBB0_6:
  vmovdqu ymm0, yword ptr [rcx + 2*r10]
  vmovdqu ymm1, yword ptr [rcx + 2*r10 + 32]
  vmovdqu ymm2, yword ptr [rcx + 2*r10 + 64]
  vmovdqu ymm3, yword ptr [rcx + 2*r10 + 96]
  vpsrld ymm0, ymm0, 16
  vpsrld ymm1, ymm1, 16
  vpsrld ymm2, ymm2, 16
  vpsrld ymm3, ymm3, 16
  vextracti128 xmm4, ymm0, 1
  vpackusdw xmm0, xmm0, xmm4
  vextracti128 xmm4, ymm1, 1
  vpackusdw xmm1, xmm1, xmm4
  vextracti128 xmm4, ymm2, 1
  vpackusdw xmm2, xmm2, xmm4
  vextracti128 xmm4, ymm3, 1
  vpackusdw xmm3, xmm3, xmm4
  vmovdqu dqword ptr [rdx + r10], xmm0
  vmovdqu dqword ptr [rdx + r10 + 16], xmm1
  vmovdqu dqword ptr [rdx + r10 + 32], xmm2
  vmovdqu dqword ptr [rdx + r10 + 48], xmm3
  add r10, 64
  cmp r9, r10
  jne @LBB0_6
  cmp r8d, eax
  je @LBB0_13
  test al, 28
  je @LBB0_12
@LBB0_9:
  mov r9, r8
  mov r8d, eax
  and r8d, 2147483644
@LBB0_10:
  vmovdqu xmm0, dqword ptr [rcx + 4*r9]
  vpsrld xmm0, xmm0, 16
  vpackusdw xmm0, xmm0, xmm0
  vmovq qword ptr [rdx + 2*r9], xmm0
  add r9, 4
  cmp r8, r9
  jne @LBB0_10
  cmp r8d, eax
  je @LBB0_13
@LBB0_12:
  movzx r9d, word ptr [rcx + 4*r8 + 2]
  mov word ptr [rdx + 2*r8], r9w
  inc r8
  cmp rax, r8
  jne @LBB0_12
@LBB0_13:
  vzeroupper
end;
{$endif}

procedure PascalQuantizeBF16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  // Convert each float to BFloat16 format
  PPasLLMUInt16Array(aQ)^[Index]:=ConvertFloat32ToBFloat16(PPasLLMFloatArray(aX)^[Index]);
 end;
end;

{$ifdef cpuamd64}
// Needs AVX2 and F16C
procedure AMD64QuantizeF16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt); assembler; {$ifdef fpc}nostackframe; ms_abi_default;{$endif}
asm
{$ifndef fpc}
 .noframe
{$endif}
  test r8d, r8d
  jle @LBB0_13
  mov eax, r8d
  cmp r8d, 3
  ja @LBB0_3
  xor r8d, r8d
  jmp @LBB0_12
@LBB0_3:
  cmp r8d, 32
  jae @LBB0_5
  xor r8d, r8d
  jmp @LBB0_9
@LBB0_5:
  mov r8d, eax
  and r8d, 2147483616
  lea r9d, [rax + rax]
  and r9d, -64
  xor r10d, r10d
@LBB0_6:
  vmovdqu ymm0, yword ptr [rcx + 2*r10]
  vmovups ymm1, yword ptr [rcx + 2*r10 + 32]
  vmovups ymm2, yword ptr [rcx + 2*r10 + 64]
  vmovups ymm3, yword ptr [rcx + 2*r10 + 96]
  vcvtps2ph dqword ptr [rdx + r10], ymm0, 4
  vcvtps2ph dqword ptr [rdx + r10 + 16], ymm1, 4
  vcvtps2ph dqword ptr [rdx + r10 + 32], ymm2, 4
  vcvtps2ph dqword ptr [rdx + r10 + 48], ymm3, 4
  add r10, 64
  cmp r9, r10
  jne @LBB0_6
  cmp r8d, eax
  je @LBB0_13
  test al, 28
  je @LBB0_12
@LBB0_9:
  mov r9, r8
  mov r8d, eax
  and r8d, 2147483644
@LBB0_10:
  vmovdqu xmm0, dqword ptr [rcx + 4*r9]
{$ifdef fpc}
  vcvtps2ph qword ptr [rdx + 2*r9], xmm0, 4
{$else}
  db $c4,$a3,$79,$1d,$04,$4a,$04
{$endif}
  add r9, 4
  cmp r8, r9
  jne @LBB0_10
  cmp r8d, eax
  je @LBB0_13
@LBB0_12:
  vmovss xmm0, dword ptr [rcx + 4*r8]
{$ifdef fpc}
  vcvtps2ph xmm0, xmm0, 4
{$else}
  db $c4,$e3,$79,$1d,$c0,$04
{$endif}
  vpextrw word ptr [rdx + 2*r8], xmm0, 0
  inc r8
  cmp rax, r8
  jne @LBB0_12
@LBB0_13:
  vzeroupper
end;
{$endif}

procedure PascalQuantizeF16(const aX,aQ:Pointer;const aCount:TPasLLMSizeInt);
var Index:TPasLLMSizeInt;
begin
 for Index:=0 to aCount-1 do begin
  // Convert each float to Float16 format
  PPasLLMUInt16Array(aQ)^[Index]:=ConvertFloat32ToFloat16(PPasLLMFloatArray(aX)^[Index]);
 end;
end;

// Quantize the given float array into the quantized tensor
procedure TPasLLMTensor.Quantize(const aX:PPasLLMFloatArray;const aCount:TPasLLMSizeInt);
begin
 case fDataType of
  TPasLLMTensorDataType.Q40:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeQ40(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeQ40(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q40NL:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeQ40NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeQ40NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q41NL:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeQ41NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeQ41NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q42NL:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeQ42NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeQ42NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q43NL:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeQ43NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeQ43NL(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q80:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeQ80(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end else begin
    PascalQuantizeQ80(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end;
  {$elseif defined(cpuaarch64)}
   AArch64QuantizeQ80(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
  {$else}
   PascalQuantizeQ80(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
  {$ifend}
  end;
  TPasLLMTensorDataType.Q3F8:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeQ3F8(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeQ3F8(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q6F16:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
    // Use the optimized AMD64 quantization function for better performance
//  AMD64QuantizeQ7F8(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
    PascalQuantizeQ6F16(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeQ6F16(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.Q7F8:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
    // Use the optimized AMD64 quantization function for better performance
//  AMD64QuantizeQ7F8(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
    PascalQuantizeQ7F8(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeQ7F8(Pointer(@aX^[0]),Pointer(@PPasLLMInt8Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.F8_E4M3:begin
   PascalQuantizeF8E4M3(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
  end;  
  TPasLLMTensorDataType.F8_E5M2:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeF8E5M2(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeF8E5M2(Pointer(@aX^[0]),Pointer(@PPasLLMUInt8Array(fValues)^[0]),aCount);
   end;   
  end;
  TPasLLMTensorDataType.BF16:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and PasLLMCPUFeatures_X86_AVX2_Mask)<>0 then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeBF16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt16Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeBF16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt16Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.F16:begin
  {$if defined(cpuamd64)}
   if (PasLLMCPUFeatures and (PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask))=(PasLLMCPUFeatures_X86_AVX2_Mask or PasLLMCPUFeatures_X86_F16C_Mask) then begin
    // Use the optimized AMD64 quantization function for better performance
    AMD64QuantizeF16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt16Array(fValues)^[0]),aCount);
   end else{$ifend}begin
    PascalQuantizeF16(Pointer(@aX^[0]),Pointer(@PPasLLMUInt16Array(fValues)^[0]),aCount);
   end;
  end;
  TPasLLMTensorDataType.F32:begin
   Move(aX^[0],fValues^,aCount*SizeOf(TPasLLMFloat));
  end;
  else begin
  end;
 end;
end;

var CPUChecked:TPasMPBool32=false;

{$if defined(cpu386) or defined(cpuamd64) or defined(cpux86_64) or defined(cpux64)}
type TCPUIDData=record
      case TPasLLMUInt32 of
       0:(
        Data:array[0..3] of TPasLLMUInt32;
       );
       1:(
        EAX,EBX,EDX,ECX:TPasLLMUInt32;
       );
       2:(
        String_:array[0..15] of AnsiChar;
       );
      end;

      PCPUIDData=^TCPUIDData;

procedure GetCPUID(EAXValue,ECXValue:TPasLLMUInt32;Data:PCPUIDData); assembler;
asm
{$if defined(cpuamd64) or defined(cpux86_64) or defined(cpux64)}
 push rbx
{$if defined(Windows) or defined(Win32) or defined(Win64)}
 // Win64 ABI (rcx, rdx, r8, ...)
 mov eax,ecx
 mov ecx,edx
//mov r8,r8
{$else}
 // SysV x64 ABI (rdi, rsi, rdx ...)
 mov eax,edi
 mov ecx,esi
 mov r8,rdx
{$ifend}
{$else}
 // register (eax, edx, ...)
 push ebx
 push edi
 mov edi,ecx
{$ifend}
 cpuid
{$if defined(cpuamd64) or defined(cpux86_64) or defined(cpux64)}
 mov dword ptr [r8+0],eax
 mov dword ptr [r8+4],ebx
 mov dword ptr [r8+8],edx
 mov dword ptr [r8+12],ecx
 pop rbx
{$else}
 mov dword ptr [edi+0],eax
 mov dword ptr [edi+4],ebx
 mov dword ptr [edi+8],edx
 mov dword ptr [edi+12],ecx
 pop edi
 pop ebx
{$ifend}
end;
{$ifend}

procedure DoCheckCPU;
{$if defined(cpu386) or defined(cpuamd64) or defined(cpux86_64) or defined(cpux64)}
var CPUIDData:TCPUIDData;
begin
 PasLLMCPUFeatures:=0;
 begin
  FillChar(CPUIDData,SizeOf(TCPUIDData),#0);
  GetCPUID(0,0,@CPUIDData);
 end;
 begin
  FillChar(CPUIDData,SizeOf(TCPUIDData),#0);
  GetCPUID(1,0,@CPUIDData);
  if (CPUIDData.ECX and (TPasLLMUInt32(1) shl 1))<>0 then begin
   PasLLMCPUFeatures:=PasLLMCPUFeatures or PasLLMCPUFeatures_X86_PCLMUL_Mask;
  end;
  if (CPUIDData.ECX and (TPasLLMUInt32(1) shl 12))<>0 then begin
   PasLLMCPUFeatures:=PasLLMCPUFeatures or PasLLMCPUFeatures_X86_FMA3_Mask;
  end;
  if (CPUIDData.ECX and (TPasLLMUInt32(1) shl 20))<>0 then begin
   PasLLMCPUFeatures:=PasLLMCPUFeatures or PasLLMCPUFeatures_X86_SSE42_Mask;
  end;
  if (CPUIDData.ECX and (TPasLLMUInt32(1) shl 28))<>0 then begin
   PasLLMCPUFeatures:=PasLLMCPUFeatures or PasLLMCPUFeatures_X86_AVX_Mask;
  end;
  if (CPUIDData.ECX and (TPasLLMUInt32(1) shl 29))<>0 then begin
   PasLLMCPUFeatures:=PasLLMCPUFeatures or PasLLMCPUFeatures_X86_F16C_Mask;
  end;
 end;
 begin
  FillChar(CPUIDData,SizeOf(TCPUIDData),#0);
  GetCPUID(7,0,@CPUIDData);
  if (CPUIDData.EBX and (TPasLLMUInt32(1) shl 5))<>0 then begin
   PasLLMCPUFeatures:=PasLLMCPUFeatures or PasLLMCPUFeatures_X86_AVX2_Mask;
  end;
 end;
end;
{$else}
begin
end;
{$ifend}

procedure CheckCPU;
begin
 if (not CPUChecked) and
    (not TPasMPInterlocked.CompareExchange(CPUChecked,TPasMPBool32(true),TPasMPBool32(false))) then begin
  DoCheckCPU;
 end;
end;

initialization

 // Check CPU
 CheckCPU;

 // Set FPU exceptions to ignore invalid operations, denormalized numbers, zero divide, overflow, underflow, and precision errors
 SetExceptionMask([exInvalidOp,exDenormalized,exZeroDivide,exOverflow,exUnderflow,exPrecision]);

 // Generate lookup tables for half-precision floating-point representation
 GenerateHalfFloatLookUpTables;

 // Generate the lookup tables for FP8E5M2 and FP8E4M3 conversion
 GenerateFP8ToFloat32LookUpTables;

end.
