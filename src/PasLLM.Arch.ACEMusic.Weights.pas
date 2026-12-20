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
unit PasLLM.Arch.ACEMusic.Weights;
{$i PasLLM.inc}

// The Flash checkpoint exposes mapped BF16 tensors and expands packed weights on demand.
interface

uses Classes,SysUtils,PasMP,PasLLM.Types,PasLLM.SafeTensors,PasLLM.Arch.Language,PasLLM.Backend.GPU;

// The music head shares the final rows of the language embedding table.
const FlashMusicFirst=248077;
      FlashMusicCount=32768;
      FlashWidth=2048;
      FlashEndText=248044;
      FlashEndTurn=248046;
      FlashVocabulary=FlashMusicFirst+FlashMusicCount;

// One cached projection owns the rounded weights used across repeated layer visits.
type { TPasLLMFlashMatrix }
     TPasLLMFlashMatrix=class
      private
       fData:TPasLLMUInt16DynamicArray;
      public
       constructor Create;
       destructor Destroy; override;
     end;

     // The weight provider resolves checkpoint names and restricted views of the vocabulary.
     { TPasLLMFlashWeights }
     TPasLLMFlashWeights=class(TPasLLMLanguageWeights)
      private
       fFile:TPasLLMSafeTensorsCheckpoint;
       fExpanded:TStringList;
       function Tensor(const aName:string):TPasLLMSafeTensorsTensor;
       function Quantized(const aName:string;const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray;
       function Expand(const aName:string):pointer;
      protected
       function MappedBF16(const aName:string):pointer; override;
      public
       constructor Create(const aPath:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU); reintroduce;
       destructor Destroy; override;
       // The packed view remains valid for the lifetime of the checkpoint.
       function DeviceMatrix(const aName:string;const aElements:TPasLLMInt32):pointer;
       function StoreProjection(const aName:string;const aValues:TPasLLMFloatDynamicArray):pointer;
       function Has(const aName:string):boolean; override;
       function DataType(const aName:string):string; override;
       function Shape(const aName:string):TPasLLMSafeTensorsShape; override;
       function ReadInt64(const aName:string):TPasLLMSafeTensorsShape; override;
       function Slice(const aName:string;const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray; override;
       function Vector(const aName:string;const aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
       function Affine(const aName:string;const aInput:TPasLLMFloatDynamicArray;const aWidth,aOut:TPasLLMInt32;
                       const aBias:boolean=true):TPasLLMFloatDynamicArray;
       function Embeddings(const aName:string;const aIDs:TPasLLMInt32DynamicArray;
                           const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
     end;

// Residual branches must have the same number of components as their destination.
procedure FlashAdd(var aTarget:TPasLLMFloatDynamicArray;const aBranch:TPasLLMFloatDynamicArray);

implementation

uses Math;

// The residual update is applied in place.
procedure FlashAdd(var aTarget:TPasLLMFloatDynamicArray;const aBranch:TPasLLMFloatDynamicArray);
var Index:TPasLLMSizeInt;
begin
 if length(aTarget)<>length(aBranch) then begin
  raise EArgumentException.Create('Mismatched Flash residual');
 end;
 for Index:=0 to length(aTarget)-1 do begin
  aTarget[Index]:=aTarget[Index]+aBranch[Index];
 end;
end;

{ TPasLLMFlashMatrix }

// Each matrix owns one stable allocation for the lifetime of the projection.
constructor TPasLLMFlashMatrix.Create;
begin
 inherited Create;
end;

// The managed array is released with the cache entry.
destructor TPasLLMFlashMatrix.Destroy;
begin
 inherited Destroy;
end;

{ TPasLLMFlashWeights }

// Read-only mapping makes the same BF16 weights available to both backends.
constructor TPasLLMFlashWeights.Create(const aPath:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
begin
 inherited Create;
 fExpanded:=TStringList.Create;
 fExpanded.OwnsObjects:=true;
 fExpanded.Sorted:=true;
 fExpanded.CaseSensitive:=true;
 fFile:=TPasLLMSafeTensorsCheckpoint.Create(aPath);
 SetDevice(aBackend,aPool);
 SetPlacement(TPasLLMLanguagePlacement.Layers,24,-1,0,-1);
 if fFile.MapReadOnly then begin
  EnableMappedBF16;
  EnableMappedHostBF16;
 end;
end;

// Cached projections and their source mapping share the model lifetime.
destructor TPasLLMFlashWeights.Destroy;
begin
 FreeAndNil(fExpanded);
 FreeAndNil(fFile);
 inherited Destroy;
end;

// The music projection aliases the shared vocabulary table.
function TPasLLMFlashWeights.Tensor(const aName:string):TPasLLMSafeTensorsTensor;
begin
 if (aName='music_head') or (aName='music_bias') then begin
  if aName='music_head' then begin
   result:=fFile.Find('model.language_model.embed_tokens.weight');
  end else begin
   result:=fFile.Find('markov_head.markov_w2.weight');
  end;
  if (not assigned(result)) or (length(result.Shape)<>2) or (result.Shape[0]<>FlashVocabulary) or
     ((aName='music_head') and (result.Shape[1]<>FlashWidth)) or
     ((aName='music_bias') and (result.Shape[1]<>256)) then begin
   raise EReadError.Create('Invalid Flash music vocabulary');
  end;
 end else begin
  result:=fFile.Find(aName);
  if not assigned(result) then begin
   result:=fFile.Find(aName+'_packed');
  end;
 end;
 if not assigned(result) then begin
  raise EReadError.Create('Missing Flash tensor '+aName);
 end;
end;

// A packed projection is addressed by its logical name.
function TPasLLMFlashWeights.Has(const aName:string):boolean;
begin
 result:=assigned(fFile.Find(aName)) or assigned(fFile.Find(aName+'_packed'));
end;

// The physical tensor determines the stored element type.
function TPasLLMFlashWeights.DataType(const aName:string):string;
begin
 result:=string(Tensor(aName).DataTypeName);
end;

// Only the music rows and the two stop logits are needed for autoregressive audio.
function TPasLLMFlashWeights.Shape(const aName:string):TPasLLMSafeTensorsShape;
begin
 result:=copy(Tensor(aName).Shape);
 if (aName='music_head') or (aName='music_bias') then begin
  result[0]:=FlashVocabulary-FlashEndText;
 end else if assigned(fFile.Find(aName+'_packed')) then begin
  result:=ReadInt64(aName+'_shape');
  if (length(result)<>2) or (result[0]<1) or (result[0]>1048576) or
     (result[1]<32) or (result[1]>65536) or ((result[1] mod 32)<>0) then begin
   raise EReadError.Create('Invalid packed Flash matrix '+aName);
  end;
 end;
end;

// Packed projections store their logical row and column counts in a pair of integers.
function TPasLLMFlashWeights.ReadInt64(const aName:string):TPasLLMSafeTensorsShape;
var Source:TPasLLMSafeTensorsTensor;
begin
 result:=nil;
 Source:=Tensor(aName);
 if (Source.DataType<>TPasLLMSafeTensorsDataType.I64) or (length(Source.Shape)<>1) or (Source.Shape[0]<>2) then begin
  raise EReadError.Create('Invalid Flash shape tensor '+aName);
 end;
 SetLength(result,2);
 Source.ReadRawData(0,2,@result[0]);
end;

// Packed weights run along the input axis. Asymmetric zero points instead
// pack eight output channels per word. Read just the groups touched by this tile.
function TPasLLMFlashWeights.Quantized(const aName:string;const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray;
var Dims:TPasLLMSafeTensorsShape;
    Source,Scale,Zero:TPasLLMSafeTensorsTensor;
    Words,Offsets:TPasLLMUInt32DynamicArray;
    Factors:TPasLLMFloatDynamicArray;
    Exponents:TPasLLMUInt8DynamicArray;
    Width,Groups,Rows,Start,FirstZero,LastZero,Index,Group,Row,Column,Shift,Value,Bias:TPasLLMInt32;
    Factor:TPasLLMFloat;
begin

 // The requested slice must cover complete rows and fit in the stored matrix.
 result:=nil;
 Dims:=Shape(aName);
 if (length(Dims)<>2) or (Dims[1]<32) or (Dims[1]>65536) or ((Dims[1] mod 32)<>0) or
    (Dims[0]<1) or (Dims[0]>1048576) or (aFirst<0) or (aCount<1) or (aCount>high(TPasLLMInt32) div 4) or
    (aFirst>((Dims[0]*Dims[1])-aCount)) or ((aFirst mod Dims[1])<>0) or ((aCount mod Dims[1])<>0) then begin
  raise EReadError.Create('Invalid Flash quantized matrix tile '+aName);
 end;
 Width:=Dims[1];
 Start:=aFirst div Width;
 Rows:=aCount div Width;
 Groups:=Width div 32;

 // The scale layout distinguishes the floating-point and integer formats.
 Source:=Tensor(aName);
 Scale:=Tensor(aName+'_scale');
 if (length(Scale.Shape)<>2) or (Scale.Shape[0]<>Dims[0]) or (length(Source.Shape)<>2) or
    (Source.Shape[0]<>Dims[0]) then begin
  raise EReadError.Create('Invalid Flash quantization scale '+aName);
 end;
 if Source.DataType=TPasLLMSafeTensorsDataType.F8_E4M3 then begin
  // FP8 uses one floating scale per row. MXFP8 uses a biased exponent per group.
  result:=Source.ReadAsFloats(aFirst,aCount);
  if (Scale.Shape[1]=1) and (Scale.DataType=TPasLLMSafeTensorsDataType.F32) then begin
   Factors:=Scale.ReadAsFloats(Start,Rows);
   for Index:=0 to length(result)-1 do begin
    result[Index]:=result[Index]*Factors[Index div Width];
   end;
  end else if (Scale.Shape[1]=Groups) and (Scale.DataType=TPasLLMSafeTensorsDataType.U8) then begin
   SetLength(Exponents,Rows*Groups);
   Scale.ReadRawData(Start*Groups,Rows*Groups,@Exponents[0]);
   for Group:=0 to length(Exponents)-1 do begin
    if Exponents[Group]=255 then begin
     raise EReadError.Create('Invalid Flash MXFP8 scale');
    end;
    Factor:=Ldexp(1.0,TPasLLMInt32(Exponents[Group])-127);
    for Index:=Group*32 to (Group*32)+31 do begin
     result[Index]:=result[Index]*Factor;
    end;
   end;
  end else begin
   raise EReadError.Create('Invalid Flash FP8 scale '+aName);
  end;
  exit;
 end;

 // Integer groups share scale factors and may also carry packed zero points.
 Zero:=fFile.Find(aName+'_zero_point');
 if (Source.DataType<>TPasLLMSafeTensorsDataType.I32) or (Scale.Shape[1]<>Groups) or
    (Scale.DataType<>TPasLLMSafeTensorsDataType.BF16) or
    (Source.Shape[1]<>(Width div (4+4*ord(assigned(Zero))))) then begin
  raise EReadError.Create('Invalid Flash integer matrix '+aName);
 end;
 SetLength(Words,Rows*Source.Shape[1]);
 Source.ReadRawData(TPasLLMInt64(Start)*Source.Shape[1],length(Words),@Words[0]);
 Factors:=Scale.ReadAsFloats(Start*Groups,Rows*Groups);
 FirstZero:=Start div 8;
 Offsets:=nil;
 if assigned(Zero) then begin
  if (Zero.DataType<>TPasLLMSafeTensorsDataType.I32) or (length(Zero.Shape)<>2) or
     (Zero.Shape[0]<>((Dims[0]+7) div 8)) or (Zero.Shape[1]<>Groups) then begin
   raise EReadError.Create('Invalid Flash zero points '+aName);
  end;
  LastZero:=(Start+Rows+7) div 8;
  SetLength(Offsets,(LastZero-FirstZero)*Groups);
  Zero.ReadRawData(FirstZero*Groups,length(Offsets),@Offsets[0]);
 end;

 // The output contains one dequantized value for every requested component.
 SetLength(result,aCount);
 for Group:=0 to length(Factors)-1 do begin
  Factor:=Factors[Group];
  if assigned(Zero) then begin
   Row:=Start+(Group div Groups);
   Column:=Group mod Groups;
   Shift:=(Row and 7)*4;
   Bias:=(Offsets[(((Row div 8)-FirstZero)*Groups)+Column] shr Shift) and 15;
   for Index:=Group*32 to (Group*32)+31 do begin
    Value:=(Words[Index shr 3] shr ((Index and 7)*4)) and 15;
    result[Index]:=(Value-Bias)*Factor;
   end;
  end else begin
   for Index:=Group*32 to (Group*32)+31 do begin
    Value:=(Words[Index shr 2] shr ((Index and 3)*8)) and 255;
    result[Index]:=(Value-128)*Factor;
   end;
  end;
 end;
end;

// The GPU projection cache is keyed by a stable host address. Keep one
// rounded BF16 image per visited matrix until the model is released.
function TPasLLMFlashWeights.Expand(const aName:string):pointer;
var Slot:TPasLLMInt32;
    Dims:TPasLLMSafeTensorsShape;
begin
 Slot:=fExpanded.IndexOf(aName);
 if Slot<0 then begin
  Dims:=Shape(aName);
  if (length(Dims)<>2) or (Dims[0]<1) or (Dims[0]>1048576) or (Dims[1]<1) or (Dims[1]>65536) then begin
   raise EReadError.Create('Invalid quantized Flash projection '+aName);
  end;
  result:=StoreProjection(aName,Quantized(aName,0,Dims[0]*Dims[1]));
 end else begin
  result:=pointer(TPasLLMFlashMatrix(fExpanded.Objects[Slot]).fData);
 end;
end;

// Physical layers share their private BF16 projection across all loop visits.
function TPasLLMFlashWeights.StoreProjection(const aName:string;const aValues:TPasLLMFloatDynamicArray):pointer;
var Index:TPasLLMSizeInt;
    Matrix:TPasLLMFlashMatrix;
    Bits:TPasLLMUInt32;
    Dims:TPasLLMSafeTensorsShape;
begin

 // The cache accepts exactly one complete projection under each name.
 Dims:=Shape(aName);
 if ((length(Dims)<>2) and ((length(Dims)<>3) or (Dims[2]<>1))) or
    (Dims[0]*Dims[1]<>length(aValues)) or (fExpanded.IndexOf(aName)>=0) then begin
  raise EArgumentException.Create('Duplicate or mismatched Flash projection '+aName);
 end;
 Matrix:=TPasLLMFlashMatrix.Create;
 try

  // The low bit of the retained half resolves ties during BF16 rounding.
  SetLength(Matrix.fData,length(aValues));
  for Index:=0 to length(aValues)-1 do begin
   Bits:=PPasLLMUInt32(@aValues[Index])^;
   Matrix.fData[Index]:=((Bits+$7fff)+((Bits shr 16) and 1)) shr 16;
  end;
  fExpanded.AddObject(aName,Matrix);
  result:=pointer(Matrix.fData);
 except
  FreeAndNil(Matrix);
  raise;
 end;
end;

// Private projections take precedence over a direct view into the mapped checkpoint.
function TPasLLMFlashWeights.MappedBF16(const aName:string):pointer;
var Source:TPasLLMSafeTensorsTensor;
    Slot:TPasLLMInt32;
begin
 result:=nil;
 Slot:=fExpanded.IndexOf(aName);
 if Slot>=0 then begin
  result:=pointer(TPasLLMFlashMatrix(fExpanded.Objects[Slot]).fData);
  exit;
 end;
 Source:=Tensor(aName);
 if Source.DataType=TPasLLMSafeTensorsDataType.BF16 then begin
  result:=Source.MappedData;
  if assigned(result) and ((aName='music_head') or (aName='music_bias')) then begin
   result:=pointer(TPasLLMPtrUInt(result)+TPasLLMPtrUInt((FlashEndText*Source.Shape[1])*2));
  end;
 end else if assigned(fFile.Find(aName+'_scale')) then begin
  result:=Expand(aName);
 end;
end;

// Device matrices use the same BF16 representation as the row projections.
function TPasLLMFlashWeights.DeviceMatrix(const aName:string;const aElements:TPasLLMInt32):pointer;
var ShapeValues:TPasLLMSafeTensorsShape;
    Count:TPasLLMInt64;
    Index:TPasLLMInt32;
begin
 ShapeValues:=Shape(aName);
 Count:=1;
 for Index:=0 to length(ShapeValues)-1 do begin
  Count:=Count*ShapeValues[Index];
 end;
 if Count<>aElements then begin
  raise EReadError.Create('Invalid device matrix '+aName);
 end;
 result:=MappedBF16(aName);
 if not assigned(result) then begin
  result:=StoreProjection(aName,Read(aName));
 end;
end;

// A slice can come from the private BF16 copy or the underlying checkpoint.
function TPasLLMFlashWeights.Slice(const aName:string;const aFirst,aCount:TPasLLMInt64):TPasLLMFloatDynamicArray;
var First:TPasLLMInt64;
    Slot,Index:TPasLLMSizeInt;
    Matrix:TPasLLMFlashMatrix;
begin

 // An expanded projection includes any local adapter update.
 Slot:=fExpanded.IndexOf(aName);
 if Slot>=0 then begin
  Matrix:=TPasLLMFlashMatrix(fExpanded.Objects[Slot]);
  if (aFirst<0) or (aCount<0) or (aFirst>length(Matrix.fData)) or (aCount>(length(Matrix.fData)-aFirst)) then begin
   raise EReadError.Create('Invalid Flash matrix slice');
  end;
  result:=nil;
  SetLength(result,aCount);
  for Index:=0 to length(result)-1 do begin
   PPasLLMUInt32(@result[Index])^:=TPasLLMUInt32(Matrix.fData[aFirst+Index]) shl 16;
  end;
  exit;
 end;

 // Vocabulary aliases offset the first row in the original tensor.
 First:=aFirst;
 if (aName='music_head') or (aName='music_bias') then begin
  inc(First,FlashEndText*Tensor(aName).Shape[1]);
 end else if assigned(fFile.Find(aName+'_scale')) then begin
  result:=Quantized(aName,aFirst,aCount);
  exit;
 end;
 result:=Tensor(aName).ReadAsFloats(First,aCount);
end;

// A vector must have exactly the requested number of elements.
function TPasLLMFlashWeights.Vector(const aName:string;const aCount:TPasLLMInt32):TPasLLMFloatDynamicArray;
begin
 if Tensor(aName).CountElements<>aCount then begin
  raise EReadError.Create('Invalid Flash vector '+aName);
 end;
 result:=Read(aName);
end;

// The optional bias is shared by all rows of the projection.
function TPasLLMFlashWeights.Affine(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                                    const aWidth,aOut:TPasLLMInt32;const aBias:boolean):TPasLLMFloatDynamicArray;
var Bias:TPasLLMFloatDynamicArray;
    Base,Index:TPasLLMSizeInt;
begin

 result:=LinearRows(aName+'.weight',aInput,aWidth);
 if length(result)<>((length(aInput) div aWidth)*aOut) then begin
  raise EReadError.Create('Invalid Flash projection '+aName);
 end;

 if aBias then begin
  Bias:=Vector(aName+'.bias',aOut);
  Base:=0;
  while Base<length(result) do begin
   for Index:=0 to aOut-1 do begin
    result[Base+Index]:=result[Base+Index]+Bias[Index];
   end;
   inc(Base,aOut);
  end;
 end;

end;

// The embedding lookup reads only the selected vocabulary rows.
function TPasLLMFlashWeights.Embeddings(const aName:string;const aIDs:TPasLLMInt32DynamicArray;
                                        const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Source:TPasLLMSafeTensorsTensor;
    Row:TPasLLMFloatDynamicArray;
    Index:TPasLLMSizeInt;
begin
 Source:=Tensor(aName);
 if (length(Source.Shape)<>2) or (Source.Shape[1]<>aWidth) then begin
  raise EReadError.Create('Invalid Flash embedding '+aName);
 end;
 result:=nil;
 SetLength(result,length(aIDs)*aWidth);
 for Index:=0 to length(aIDs)-1 do begin
  Row:=Source.ReadAsFloats(TPasLLMInt64(aIDs[Index])*aWidth,aWidth);
  Move(Row[0],result[Index*aWidth],aWidth*4);
 end;
end;

end.
