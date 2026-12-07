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
unit PasLLM.Arch.Flux3Image.Quant;
{$i PasLLM.inc}

interface

uses PasLLM.Types,PasLLM.SafeTensors,PasLLM.Arch.ACEStep.Condition.Layers;

// Native FP8 row scales and ModelOpt's block-scaled NVFP4 are stored with individual linear layers.
function Flux3ProjectionWidth(const aMatrix:TPasLLMSafeTensorsTensor):TPasLLMInt32;
function Flux3QuantizedProject(const aLayers:TPasLLMCondLayers;const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aName:string;
                              const aMatrix:TPasLLMSafeTensorsTensor;const aValues:TPasLLMFloatDynamicArray;
                              const aInputs,aOutputs:TPasLLMInt32):TPasLLMFloatDynamicArray;
function Flux3BFloat16(const aValue:TPasLLMFloat):TPasLLMFloat;

implementation

uses SysUtils,Math,PasLLM.Image;

const BlockWidth=16;
      E2M1:array[0..15] of TPasLLMFloat=(0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6);

function Flux3ProjectionWidth(const aMatrix:TPasLLMSafeTensorsTensor):TPasLLMInt32;
var Scale:TPasLLMInt32;
begin

 Scale:=1+ord(aMatrix.DataType=TPasLLMSafeTensorsDataType.U8);
 if (length(aMatrix.Shape)<>2) or (aMatrix.Shape[1]<=0) or (aMatrix.Shape[1]>(High(TPasLLMInt32) div Scale)) then begin
  raise EArgumentException.Create('Invalid FLUX 3 linear input dimension');
 end;
 result:=aMatrix.Shape[1]*Scale;

end;

function Flux3BFloat16(const aValue:TPasLLMFloat):TPasLLMFloat;
var Bits:TPasLLMUInt32;
begin

 Bits:=PPasLLMUInt32(@aValue)^;
 if (Bits and $7f800000)=$7f800000 then begin
  raise EPasLLMImage.Create('Non-finite FLUX 3 tensor value');
 end;
 Bits:=(TPasLLMUInt32(TPasLLMUInt64(Bits)+$7fff+((Bits shr 16) and 1))) and $ffff0000;
 result:=PPasLLMFloat(@Bits)^;

end;

function E4M3Value(const aValue:TPasLLMFloat):TPasLLMFloat;
var Magnitude,Spacing:TPasLLMFloat;
    Exponent:TPasLLMUInt32;
begin

 // E4M3FN's subnormal spacing is 2^-9. Normal numbers retain three fraction bits.
 Magnitude:=min(448.0,abs(aValue));
 Exponent:=(PPasLLMUInt32(@Magnitude)^ shr 23) and $ff;
 Exponent:=(max(TPasLLMUInt32(121),Exponent)-3) shl 23;
 Spacing:=PPasLLMFloat(@Exponent)^;
 result:=round(Magnitude/Spacing)*Spacing;
 if aValue<0 then begin
  result:=-result;
 end;

end;

function E2M1Value(const aValue:TPasLLMFloat):TPasLLMFloat;
const Midpoints:array[0..6] of TPasLLMFloat=(0.25,0.75,1.25,1.75,2.5,3.5,5.0);
var Code:TPasLLMInt32;
    Magnitude:TPasLLMFloat;
begin

 Magnitude:=abs(aValue);
 Code:=0;
 while Code<7 do begin
  // At a midpoint, choose the code with its low mantissa bit clear.
  if (Magnitude<Midpoints[Code]) or ((Magnitude=Midpoints[Code]) and (not odd(Code))) then begin
   break;
  end;
  inc(Code);
 end;
 result:=E2M1[Code+(ord(aValue<0)*8)];

end;

function Flux3QuantizedProject(const aLayers:TPasLLMCondLayers;const aCheckpoint:TPasLLMSafeTensorsCheckpoint;const aName:string;
                              const aMatrix:TPasLLMSafeTensorsTensor;const aValues:TPasLLMFloatDynamicArray;
                              const aInputs,aOutputs:TPasLLMInt32):TPasLLMFloatDynamicArray;
const TileElements=4*1024*1024;
var Input,RowsScale,Weights,Scales,Tile:TPasLLMFloatDynamicArray;
    Nibbles:TPasLLMUInt8DynamicArray;
    ScaleTensor:TPasLLMSafeTensorsTensor;
    Source,Kernel:TPasLLMCondTensor;
    First,Count,Row,Block,Channel,Rows,Offset,Column,Width:TPasLLMInt32;
    Start,Index:TPasLLMSizeInt;
    GlobalInput,GlobalWeight,Maximum,Scale,Factor:TPasLLMFloat;
    IsFourBit:boolean;

 function Scalar(const aSuffix:string):TPasLLMFloat;
 var Tensor:TPasLLMSafeTensorsTensor;
 begin

  Tensor:=aCheckpoint.Find(aName+aSuffix);
  if (not assigned(Tensor)) or (Tensor.DataType<>TPasLLMSafeTensorsDataType.F32) or (length(Tensor.Shape)<>0) then begin
   raise EArgumentException.Create('Missing FLUX 3 scalar '+aName+aSuffix);
  end;
  result:=Tensor.ReadAsFloats[0];
  if IsNan(result) or IsInfinite(result) or (result<0) then begin
   raise EArgumentException.Create('Invalid FLUX 3 scale '+aName+aSuffix);
  end;

 end;

begin

 result:=nil;
 if (not assigned(aLayers)) or (not assigned(aCheckpoint)) or (not assigned(aMatrix)) or
    (aInputs<1) or (aOutputs<1) or (Flux3ProjectionWidth(aMatrix)<>aInputs) or (aMatrix.Shape[0]<>aOutputs) or
    (length(aValues)=0) or ((length(aValues) mod aInputs)<>0) or ((length(aValues) div aInputs)>(High(TPasLLMInt32) div aOutputs)) then begin
  raise EArgumentException.Create('Invalid FLUX 3 quantized matrix shape for '+aName);
 end;
 Rows:=length(aValues) div aInputs;
 IsFourBit:=aMatrix.DataType=TPasLLMSafeTensorsDataType.U8;
 ScaleTensor:=aCheckpoint.Find(aName+'.weight_scale');
 if not assigned(ScaleTensor) then begin
  raise EArgumentException.Create('Missing FLUX 3 weight scale for '+aName);
 end;

 if IsFourBit then begin
  if ((aInputs mod BlockWidth)<>0) or (ScaleTensor.DataType<>TPasLLMSafeTensorsDataType.F8_E4M3) or
     (length(ScaleTensor.Shape)<>2) or (ScaleTensor.Shape[0]<>aOutputs) or (ScaleTensor.Shape[1]<>(aInputs div BlockWidth)) then begin
   raise EArgumentException.Create('Invalid FLUX 3 NVFP4 block scales for '+aName);
  end;
  GlobalInput:=Scalar('.input_scale');
  GlobalWeight:=Scalar('.weight_scale_2');
  Width:=BlockWidth;
 end else begin
  if (aMatrix.DataType<>TPasLLMSafeTensorsDataType.F8_E4M3) or (ScaleTensor.DataType<>TPasLLMSafeTensorsDataType.F32) or
     (length(ScaleTensor.Shape)<>1) or (ScaleTensor.Shape[0]<>aOutputs) then begin
   raise EArgumentException.Create('Invalid FLUX 3 FP8 row scales for '+aName);
  end;
  GlobalInput:=1.0;
  GlobalWeight:=1.0;
  Width:=aInputs;
 end;

 // Both published linears first round the activation to BF16, then quantize each row or group of 16.
 SetLength(Input,length(aValues));
 SetLength(RowsScale,Rows);
 for Row:=0 to Rows-1 do begin
  for Block:=0 to (aInputs div Width)-1 do begin

   Start:=(TPasLLMSizeInt(Row)*aInputs)+(Block*Width);
   Maximum:=0.0;
   for Channel:=0 to Width-1 do begin
    Input[Start+Channel]:=Flux3BFloat16(aValues[Start+Channel]);
    Maximum:=max(Maximum,abs(Input[Start+Channel]));
   end;

   if IsFourBit then begin
    Factor:=max(GlobalInput,1e-8);
    Scale:=E4M3Value((Maximum/6.0)/Factor);
    if Scale>0 then begin
     Factor:=1.0/(Scale*Factor);
    end else begin
     Factor:=0.0;
    end;
    for Channel:=0 to Width-1 do begin
     Input[Start+Channel]:=E2M1Value(Input[Start+Channel]*Factor)*Scale;
    end;
    RowsScale[Row]:=GlobalInput*GlobalWeight;
   end else begin
    Scale:=max(1e-12,Maximum/448.0);
    for Channel:=0 to Width-1 do begin
     Input[Start+Channel]:=E4M3Value(Input[Start+Channel]/Scale);
    end;
    RowsScale[Row]:=Scale;
   end;

  end;
 end;

 SetLength(result,CondCount(Rows,aOutputs));
 First:=0;
 while First<aOutputs do begin

  Count:=min(aOutputs-First,max(1,TileElements div aInputs));
  if IsFourBit then begin
   // The on-disk scale grid is row-major. The even column is in the low nibble.
   Scales:=ScaleTensor.ReadAsFloats(TPasLLMInt64(First)*(aInputs div BlockWidth),TPasLLMInt64(Count)*(aInputs div BlockWidth));
   SetLength(Weights,CondCount(Count,aInputs));
   SetLength(Nibbles,length(Weights) div 2);
   aMatrix.ReadRawData(TPasLLMInt64(First)*(aInputs div 2),length(Nibbles),@Nibbles[0]);
   for Index:=0 to length(Nibbles)-1 do begin
    Scale:=Scales[Index div (BlockWidth div 2)];
    Weights[Index*2]:=E2M1[Nibbles[Index] and 15]*Scale;
    Weights[(Index*2)+1]:=E2M1[Nibbles[Index] shr 4]*Scale;
   end;
  end else begin
   Weights:=aMatrix.ReadAsFloats(TPasLLMInt64(First)*aInputs,TPasLLMInt64(Count)*aInputs);
   Scales:=ScaleTensor.ReadAsFloats(First,Count);
  end;

  aLayers.BeginLayer;
  try
   Source:=aLayers.Load(Input,aInputs);
   Kernel:=aLayers.Load(Weights,aInputs);
   Tile:=aLayers.Read(aLayers.Project(Source,Kernel));
  finally
   aLayers.EndLayer;
  end;

  for Row:=0 to Rows-1 do begin
   Start:=TPasLLMSizeInt(Row)*aOutputs+First;
   Offset:=Row*Count;
   for Column:=0 to Count-1 do begin
    Scale:=RowsScale[Row];
    if not IsFourBit then begin
     Scale:=Scale*Scales[Column];
    end;
    result[Start+Column]:=Flux3BFloat16(Tile[Offset+Column]*Scale);
   end;
  end;
  inc(First,Count);

 end;

end;

end.

