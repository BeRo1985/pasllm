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
unit PasLLM.Image.QOI;
{$i PasLLM.inc}

interface

uses SysUtils,
     PasLLM.Types;

// The four bytes that open every QOI stream.
type TPasLLMQOIMagic=array[0..3] of TPasLLMRawByteChar;
     PPasLLMQOIMagic=^TPasLLMQOIMagic;

// The magic of a QOI stream, for callers that detect the format by content.
const PasLLMQOIMagic:TPasLLMQOIMagic=('q','o','i','f');

// Decodes a QOI stream into straight-alpha RGBA8 pixels in top-to-bottom row order. aSRGB reports whether the stream
// declares sRGB rather than linear channels. With aHeaderOnly only the dimensions are read and aImageData stays empty.
// Returns false for data that is not a valid QOI stream.
function PasLLMLoadQOIImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;
                            out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean;out aSRGB:boolean):boolean;

// Encodes straight-alpha RGBA8 pixels in top-to-bottom row order as a four-channel QOI stream.
function PasLLMSaveQOIImage(const aImageData:TPasLLMPointer;const aImageWidth,aImageHeight:TPasLLMInt32;
                            out aDestData:TPasLLMUInt8DynamicArray;const aSRGB:boolean=true):boolean;

implementation

// Chunk tags; the two-bit tags occupy the upper bits of the first byte, the eight-bit tags the whole byte.
const QOIOperationIndex=$00;

      QOIOperationDifference=$40;

      QOIOperationLuma=$80;

      QOIOperationRun=$c0;

      QOIOperationRGB=$fe;

      QOIOperationRGBA=$ff;

      QOIMaskTwoBits=$c0;

      // Values of the color space field
      QOIColorSpaceSRGB=0;

      QOIColorSpaceLinear=1;

      // Size of the header and of the end marker
      QOIHeaderSize=14;

      QOIPaddingSize=8;

      // Largest pixel count a stream may declare
      QOIPixelsMaximum=TPasLLMInt64(400000000);

      // Longest run a single run chunk can encode
      QOIRunMaximum=62;

      // The magic read as a big-endian 32-bit value
      QOIMagicValue=TPasLLMUInt32($716f6966);

// One pixel, readable as channels or as one 32-bit word for comparisons.
type TPasLLMQOIColor=packed record
      case boolean of
       false:(
        Red:TPasLLMUInt8;
        Green:TPasLLMUInt8;
        Blue:TPasLLMUInt8;
        Alpha:TPasLLMUInt8;
       );
       true:(
        Value:TPasLLMUInt32;
       );
     end;
     PPasLLMQOIColor=^TPasLLMQOIColor;

     // The running array of recently seen pixels, addressed by the color hash
     TPasLLMQOIColorIndex=array[0..63] of TPasLLMQOIColor;

// The end marker: seven zero bytes and a one.
const QOIPadding:array[0..QOIPaddingSize-1] of TPasLLMUInt8=(0,0,0,0,0,0,0,1);

// Position of a pixel in the running array.
function QOIColorHash(const aColor:TPasLLMQOIColor):TPasLLMInt32;
begin
 result:=((((aColor.Red*3)+(aColor.Green*5))+(aColor.Blue*7))+(aColor.Alpha*11)) and 63;
end;

// Reads a big-endian 32-bit value and advances the position.
function QOIRead32(const aBytes:PPasLLMUInt8Array;var aPosition:TPasLLMSizeInt):TPasLLMUInt32;
begin
 result:=(((TPasLLMUInt32(aBytes^[aPosition]) shl 24) or
           (TPasLLMUInt32(aBytes^[aPosition+1]) shl 16)) or
          (TPasLLMUInt32(aBytes^[aPosition+2]) shl 8)) or
         TPasLLMUInt32(aBytes^[aPosition+3]);
 inc(aPosition,4);
end;

// Writes one byte and advances the position.
procedure QOIWrite8(const aBytes:PPasLLMUInt8Array;var aPosition:TPasLLMSizeInt;const aValue:TPasLLMUInt32);
begin
 aBytes^[aPosition]:=TPasLLMUInt8(aValue and $ff);
 inc(aPosition);
end;

// Writes a big-endian 32-bit value and advances the position.
procedure QOIWrite32(const aBytes:PPasLLMUInt8Array;var aPosition:TPasLLMSizeInt;const aValue:TPasLLMUInt32);
begin
 aBytes^[aPosition]:=TPasLLMUInt8((aValue shr 24) and $ff);
 aBytes^[aPosition+1]:=TPasLLMUInt8((aValue shr 16) and $ff);
 aBytes^[aPosition+2]:=TPasLLMUInt8((aValue shr 8) and $ff);
 aBytes^[aPosition+3]:=TPasLLMUInt8(aValue and $ff);
 inc(aPosition,4);
end;

// Wraps a channel difference into the signed byte range, as the format computes differences modulo 256.
function QOIWrapDifference(const aValue:TPasLLMInt32):TPasLLMInt32;
begin
 result:=((aValue+128) and $ff)-128;
end;

function PasLLMLoadQOIImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;
                            out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean;out aSRGB:boolean):boolean;
var Bytes:PPasLLMUInt8Array;
    Position,ChunksEnd,PixelCount,PixelIndex:TPasLLMSizeInt;
    Magic,Width,Height,First,Second:TPasLLMUInt32;
    Channels,ColorSpace,Run,GreenDifference:TPasLLMInt32;
    Pixel:TPasLLMQOIColor;
    ColorIndex:TPasLLMQOIColorIndex;
begin

 result:=false;
 aImageData:=nil;
 aImageWidth:=0;
 aImageHeight:=0;
 aSRGB:=false;

 // A stream holds at least the header and the end marker
 if (not assigned(aData)) or (aDataSize<(QOIHeaderSize+QOIPaddingSize)) then begin
  exit;
 end;

 // Header: magic, width, height, channel count and color space
 Bytes:=aData;
 Position:=0;
 Magic:=QOIRead32(Bytes,Position);
 Width:=QOIRead32(Bytes,Position);
 Height:=QOIRead32(Bytes,Position);
 Channels:=Bytes^[Position];
 ColorSpace:=Bytes^[Position+1];
 inc(Position,2);
 if (Magic<>QOIMagicValue) or
    (Width=0) or (Height=0) or (Width>TPasLLMUInt32(high(TPasLLMInt32))) or (Height>TPasLLMUInt32(high(TPasLLMInt32))) or
    ((Channels<>3) and (Channels<>4)) or ((ColorSpace<>QOIColorSpaceSRGB) and (ColorSpace<>QOIColorSpaceLinear)) or
    ((TPasLLMInt64(Width)*Height)>QOIPixelsMaximum) then begin
  exit;
 end;
 aImageWidth:=Width;
 aImageHeight:=Height;
 aSRGB:=ColorSpace=QOIColorSpaceSRGB;
 if aHeaderOnly then begin
  result:=true;
  exit;
 end;

 // Decoder state as the format defines it: an empty running array and an opaque black previous pixel
 PixelCount:=TPasLLMSizeInt(Width)*TPasLLMSizeInt(Height);
 SetLength(aImageData,PixelCount*4);
 FillChar(ColorIndex,SizeOf(TPasLLMQOIColorIndex),#0);
 Pixel.Red:=0;
 Pixel.Green:=0;
 Pixel.Blue:=0;
 Pixel.Alpha:=255;
 Run:=0;

 // Chunks end before the end marker; the longest chunk reads four bytes past its tag, which the marker covers.
 // Pixels after the last chunk repeat the previous pixel.
 ChunksEnd:=aDataSize-QOIPaddingSize;
 for PixelIndex:=0 to PixelCount-1 do begin

  if Run>0 then begin
   dec(Run);
  end else if Position<ChunksEnd then begin

   First:=Bytes^[Position];
   inc(Position);
   case First of
    QOIOperationRGB:begin
     Pixel.Red:=Bytes^[Position];
     Pixel.Green:=Bytes^[Position+1];
     Pixel.Blue:=Bytes^[Position+2];
     inc(Position,3);
    end;
    QOIOperationRGBA:begin
     Pixel.Red:=Bytes^[Position];
     Pixel.Green:=Bytes^[Position+1];
     Pixel.Blue:=Bytes^[Position+2];
     Pixel.Alpha:=Bytes^[Position+3];
     inc(Position,4);
    end;
    else begin
     case First and QOIMaskTwoBits of
      QOIOperationIndex:begin
       Pixel:=ColorIndex[First and 63];
      end;
      QOIOperationDifference:begin
       Pixel.Red:=TPasLLMUInt8((Pixel.Red+(((First shr 4) and 3)-2)) and $ff);
       Pixel.Green:=TPasLLMUInt8((Pixel.Green+(((First shr 2) and 3)-2)) and $ff);
       Pixel.Blue:=TPasLLMUInt8((Pixel.Blue+((First and 3)-2)) and $ff);
      end;
      QOIOperationLuma:begin
       Second:=Bytes^[Position];
       inc(Position);
       GreenDifference:=TPasLLMInt32(First and 63)-32;
       Pixel.Red:=TPasLLMUInt8((Pixel.Red+((GreenDifference-8)+TPasLLMInt32((Second shr 4) and 15))) and $ff);
       Pixel.Green:=TPasLLMUInt8((Pixel.Green+GreenDifference) and $ff);
       Pixel.Blue:=TPasLLMUInt8((Pixel.Blue+((GreenDifference-8)+TPasLLMInt32(Second and 15))) and $ff);
      end;
      else begin
       Run:=First and 63;
      end;
     end;
    end;
   end;

   ColorIndex[QOIColorHash(Pixel)]:=Pixel;

  end;

  PPasLLMQOIColor(TPasLLMPointer(@aImageData[PixelIndex*4]))^:=Pixel;

 end;

 result:=true;

end;

function PasLLMSaveQOIImage(const aImageData:TPasLLMPointer;const aImageWidth,aImageHeight:TPasLLMInt32;
                            out aDestData:TPasLLMUInt8DynamicArray;const aSRGB:boolean):boolean;
var Bytes:PPasLLMUInt8Array;
    Pixels:PPasLLMQOIColor;
    Position,PixelCount,PixelIndex:TPasLLMSizeInt;
    Run,IndexPosition,RedDifference,GreenDifference,BlueDifference,GreenRedDifference,GreenBlueDifference,
    PaddingIndex:TPasLLMInt32;
    Previous,Pixel:TPasLLMQOIColor;
    ColorIndex:TPasLLMQOIColorIndex;
begin

 result:=false;
 aDestData:=nil;
 if (not assigned(aImageData)) or (aImageWidth<=0) or (aImageHeight<=0) or
    ((TPasLLMInt64(aImageWidth)*aImageHeight)>QOIPixelsMaximum) then begin
  exit;
 end;

 // Worst case: one RGBA chunk of five bytes per pixel between header and end marker
 PixelCount:=TPasLLMSizeInt(aImageWidth)*TPasLLMSizeInt(aImageHeight);
 SetLength(aDestData,(QOIHeaderSize+QOIPaddingSize)+(PixelCount*5));
 Bytes:=@aDestData[0];
 Position:=0;

 // Header with four channels
 QOIWrite32(Bytes,Position,QOIMagicValue);
 QOIWrite32(Bytes,Position,TPasLLMUInt32(aImageWidth));
 QOIWrite32(Bytes,Position,TPasLLMUInt32(aImageHeight));
 QOIWrite8(Bytes,Position,4);
 if aSRGB then begin
  QOIWrite8(Bytes,Position,QOIColorSpaceSRGB);
 end else begin
  QOIWrite8(Bytes,Position,QOIColorSpaceLinear);
 end;

 // Encoder state matches the decoder state
 FillChar(ColorIndex,SizeOf(TPasLLMQOIColorIndex),#0);
 Previous.Red:=0;
 Previous.Green:=0;
 Previous.Blue:=0;
 Previous.Alpha:=255;
 Run:=0;

 Pixels:=aImageData;
 for PixelIndex:=0 to PixelCount-1 do begin

  Pixel:=Pixels^;
  inc(Pixels);

  if Pixel.Value=Previous.Value then begin

   // Repeated pixels extend the run, which ends at its maximum length or with the last pixel
   inc(Run);
   if (Run=QOIRunMaximum) or (PixelIndex=(PixelCount-1)) then begin
    QOIWrite8(Bytes,Position,QOIOperationRun or TPasLLMUInt32(Run-1));
    Run:=0;
   end;

  end else begin

   // A different pixel first closes an open run
   if Run>0 then begin
    QOIWrite8(Bytes,Position,QOIOperationRun or TPasLLMUInt32(Run-1));
    Run:=0;
   end;

   // Then the shortest chunk that reproduces it: index, small difference, luma difference, RGB or RGBA
   IndexPosition:=QOIColorHash(Pixel);
   if ColorIndex[IndexPosition].Value=Pixel.Value then begin
    QOIWrite8(Bytes,Position,QOIOperationIndex or TPasLLMUInt32(IndexPosition));
   end else begin
    ColorIndex[IndexPosition]:=Pixel;
    if Pixel.Alpha=Previous.Alpha then begin
     RedDifference:=QOIWrapDifference(TPasLLMInt32(Pixel.Red)-TPasLLMInt32(Previous.Red));
     GreenDifference:=QOIWrapDifference(TPasLLMInt32(Pixel.Green)-TPasLLMInt32(Previous.Green));
     BlueDifference:=QOIWrapDifference(TPasLLMInt32(Pixel.Blue)-TPasLLMInt32(Previous.Blue));
     GreenRedDifference:=QOIWrapDifference(RedDifference-GreenDifference);
     GreenBlueDifference:=QOIWrapDifference(BlueDifference-GreenDifference);
     if ((RedDifference>-3) and (RedDifference<2)) and
        ((GreenDifference>-3) and (GreenDifference<2)) and
        ((BlueDifference>-3) and (BlueDifference<2)) then begin
      QOIWrite8(Bytes,Position,QOIOperationDifference or
                               TPasLLMUInt32((((RedDifference+2) shl 4) or ((GreenDifference+2) shl 2)) or (BlueDifference+2)));
     end else if ((GreenRedDifference>-9) and (GreenRedDifference<8)) and
                 ((GreenDifference>-33) and (GreenDifference<32)) and
                 ((GreenBlueDifference>-9) and (GreenBlueDifference<8)) then begin
      QOIWrite8(Bytes,Position,QOIOperationLuma or TPasLLMUInt32(GreenDifference+32));
      QOIWrite8(Bytes,Position,TPasLLMUInt32(((GreenRedDifference+8) shl 4) or (GreenBlueDifference+8)));
     end else begin
      QOIWrite8(Bytes,Position,QOIOperationRGB);
      QOIWrite8(Bytes,Position,Pixel.Red);
      QOIWrite8(Bytes,Position,Pixel.Green);
      QOIWrite8(Bytes,Position,Pixel.Blue);
     end;
    end else begin
     QOIWrite8(Bytes,Position,QOIOperationRGBA);
     QOIWrite8(Bytes,Position,Pixel.Red);
     QOIWrite8(Bytes,Position,Pixel.Green);
     QOIWrite8(Bytes,Position,Pixel.Blue);
     QOIWrite8(Bytes,Position,Pixel.Alpha);
    end;
   end;

  end;

  Previous:=Pixel;

 end;

 // End marker, then trim the buffer to the written size
 for PaddingIndex:=0 to QOIPaddingSize-1 do begin
  QOIWrite8(Bytes,Position,QOIPadding[PaddingIndex]);
 end;
 SetLength(aDestData,Position);

 result:=true;

end;

end.
