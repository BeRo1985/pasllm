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
unit PasLLM.Image.BMP;
{$i PasLLM.inc}

interface

uses SysUtils,
     PasLLM.Types;

// Decodes a BMP stream into straight-alpha RGBA8 pixels in top-to-bottom row order. Reads the OS/2 core header and the
// Windows info headers up to version 5 with 1, 2, 4, 8, 16, 24 and 32 bits per pixel, RLE8, RLE4, bit fields and alpha
// bit fields. With aHeaderOnly only the dimensions are read and aImageData stays empty. Returns false for data that is
// not a supported BMP stream.
function PasLLMLoadBMPImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;
                            out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean):boolean;

// Encodes straight-alpha RGBA8 pixels in top-to-bottom row order as a BMP stream: 24 bits per pixel when every pixel
// is opaque, otherwise 32 bits per pixel with a version 5 header and an alpha mask.
function PasLLMSaveBMPImage(const aImageData:TPasLLMPointer;const aImageWidth,aImageHeight:TPasLLMInt32;
                            out aDestData:TPasLLMUInt8DynamicArray):boolean;

implementation

// Compression methods of the info header
const BMPCompressionRGB=0;

      BMPCompressionRLE8=1;

      BMPCompressionRLE4=2;

      BMPCompressionBitFields=3;

      BMPCompressionAlphaBitFields=6;

      // Sizes of the file header and of the info header variants
      BMPFileHeaderSize=14;

      BMPCoreHeaderSize=12;

      BMPInfoHeaderSize=40;

      BMPV3HeaderSize=56;

      BMPV5HeaderSize=124;

      // Offset of the bit masks inside a header of version 2 or later, counted from the start of the file
      BMPHeaderMaskOffset=BMPFileHeaderSize+BMPInfoHeaderSize;

      // Largest pixel count accepted, a guard against absurd dimensions in small files
      BMPPixelsMaximum=TPasLLMInt64(1) shl 28;

      // Resolution written into new files, 72 dots per inch
      BMPPixelsPerMeter=2835;

      // The sRGB color space tag and the picture rendering intent of a version 5 header
      BMPColorSpaceSRGB=TPasLLMUInt32($73524742);

      BMPIntentImages=4;

// One color channel of a pixel word, described by its bit mask.
type TPasLLMBMPChannel=record
      Mask:TPasLLMUInt32;
      Shift:TPasLLMInt32;
      Maximum:TPasLLMUInt32;
     end;
     PPasLLMBMPChannel=^TPasLLMBMPChannel;

     // A palette entry as RGB8
     TPasLLMBMPPaletteEntry=packed record
      Red:TPasLLMUInt8;
      Green:TPasLLMUInt8;
      Blue:TPasLLMUInt8;
     end;
     PPasLLMBMPPaletteEntry=^TPasLLMBMPPaletteEntry;

     // The largest palette, for eight bits per pixel
     TPasLLMBMPPalette=array[0..255] of TPasLLMBMPPaletteEntry;

// Reads a little-endian 16-bit value.
function BMPRead16(const aBytes:PPasLLMUInt8Array;const aOffset:TPasLLMSizeInt):TPasLLMUInt32;
begin
 result:=TPasLLMUInt32(aBytes^[aOffset]) or (TPasLLMUInt32(aBytes^[aOffset+1]) shl 8);
end;

// Reads a little-endian 32-bit value.
function BMPRead32(const aBytes:PPasLLMUInt8Array;const aOffset:TPasLLMSizeInt):TPasLLMUInt32;
begin
 result:=((TPasLLMUInt32(aBytes^[aOffset]) or
           (TPasLLMUInt32(aBytes^[aOffset+1]) shl 8)) or
          (TPasLLMUInt32(aBytes^[aOffset+2]) shl 16)) or
         (TPasLLMUInt32(aBytes^[aOffset+3]) shl 24);
end;

// Writes a little-endian 16-bit value.
procedure BMPWrite16(const aBytes:PPasLLMUInt8Array;const aOffset:TPasLLMSizeInt;const aValue:TPasLLMUInt32);
begin
 aBytes^[aOffset]:=TPasLLMUInt8(aValue and $ff);
 aBytes^[aOffset+1]:=TPasLLMUInt8((aValue shr 8) and $ff);
end;

// Writes a little-endian 32-bit value.
procedure BMPWrite32(const aBytes:PPasLLMUInt8Array;const aOffset:TPasLLMSizeInt;const aValue:TPasLLMUInt32);
begin
 aBytes^[aOffset]:=TPasLLMUInt8(aValue and $ff);
 aBytes^[aOffset+1]:=TPasLLMUInt8((aValue shr 8) and $ff);
 aBytes^[aOffset+2]:=TPasLLMUInt8((aValue shr 16) and $ff);
 aBytes^[aOffset+3]:=TPasLLMUInt8((aValue shr 24) and $ff);
end;

// Derives shift and largest value of a channel from its mask; a zero mask marks an absent channel.
procedure BMPSetupChannel(out aChannel:TPasLLMBMPChannel;const aMask:TPasLLMUInt32);
begin
 aChannel.Mask:=aMask;
 aChannel.Shift:=0;
 aChannel.Maximum:=0;
 if aMask<>0 then begin
  while ((aMask shr aChannel.Shift) and 1)=0 do begin
   inc(aChannel.Shift);
  end;
  aChannel.Maximum:=aMask shr aChannel.Shift;
 end;
end;

// Extracts a channel from a pixel word and scales it to eight bits, as value*255/maximum rounded down.
function BMPExtractChannel(const aChannel:TPasLLMBMPChannel;const aPixel:TPasLLMUInt32;const aDefault:TPasLLMUInt8):TPasLLMUInt8;
begin
 if aChannel.Maximum=0 then begin
  result:=aDefault;
 end else begin
  result:=TPasLLMUInt8((TPasLLMUInt64((aPixel and aChannel.Mask) shr aChannel.Shift)*255) div aChannel.Maximum);
 end;
end;

function PasLLMLoadBMPImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;
                            out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean):boolean;
var Bytes:PPasLLMUInt8Array;
    InfoSizeValue,DataOffsetValue,RowSizeValue:TPasLLMInt64;
    InfoSize,DataOffset,PaletteOffset,MaskOffset,RowSize,RowOffset,TargetOffset,Position,Available:TPasLLMSizeInt;
    Width,Height,Bits,Compression,ColorsUsed,PaletteCount,PaletteEntrySize,PaletteIndex,PixelsPerByte,IndexMask,
    RowIndex,ImageRow,ColumnIndex,Count,RunIndex,ByteCount,Value,MaskCount:TPasLLMInt32;
    PixelWord:TPasLLMUInt32;
    TopDown,Finished:boolean;
    Red,Green,Blue,Alpha:TPasLLMBMPChannel;
    Palette:TPasLLMBMPPalette;
    Indices:TPasLLMUInt8DynamicArray;
    Entry:PPasLLMBMPPaletteEntry;
    Target:PPasLLMUInt8Array;
begin

 result:=false;
 aImageData:=nil;
 aImageWidth:=0;
 aImageHeight:=0;

 // File header with the magic and the offset of the pixel data, followed by the size of the info header
 if (not assigned(aData)) or (aDataSize<(BMPFileHeaderSize+4)) then begin
  exit;
 end;
 Bytes:=aData;
 if (Bytes^[0]<>ord('B')) or (Bytes^[1]<>ord('M')) then begin
  exit;
 end;
 DataOffsetValue:=BMPRead32(Bytes,10);
 InfoSizeValue:=BMPRead32(Bytes,BMPFileHeaderSize);
 if (InfoSizeValue>(aDataSize-BMPFileHeaderSize)) or (DataOffsetValue>=aDataSize) then begin
  exit;
 end;
 DataOffset:=DataOffsetValue;
 InfoSize:=InfoSizeValue;

 // Dimensions, bit depth and compression from the OS/2 core header or from a Windows info header of any version
 if InfoSize=BMPCoreHeaderSize then begin
  Width:=BMPRead16(Bytes,18);
  Height:=BMPRead16(Bytes,20);
  Bits:=BMPRead16(Bytes,24);
  Compression:=BMPCompressionRGB;
  ColorsUsed:=0;
  PaletteEntrySize:=3;
 end else if InfoSize>=BMPInfoHeaderSize then begin
  Width:=TPasLLMInt32(BMPRead32(Bytes,18));
  Height:=TPasLLMInt32(BMPRead32(Bytes,22));
  Bits:=BMPRead16(Bytes,28);
  Compression:=TPasLLMInt32(BMPRead32(Bytes,30));
  ColorsUsed:=TPasLLMInt32(BMPRead32(Bytes,46));
  PaletteEntrySize:=4;
 end else begin
  exit;
 end;

 // A negative height marks rows stored from top to bottom
 TopDown:=Height<0;
 if TopDown then begin
  if Height=low(TPasLLMInt32) then begin
   exit;
  end;
  Height:=-Height;
 end;
 if (Width<=0) or (Height<=0) or ((TPasLLMInt64(Width)*Height)>BMPPixelsMaximum) or
    (not ((Bits=1) or (Bits=2) or (Bits=4) or (Bits=8) or (Bits=16) or (Bits=24) or (Bits=32))) then begin
  exit;
 end;

 // Each compression allows only certain depths, and the run-length forms only bottom-up rows
 case Compression of
  BMPCompressionRGB:begin
  end;
  BMPCompressionRLE8:begin
   if (Bits<>8) or TopDown then begin
    exit;
   end;
  end;
  BMPCompressionRLE4:begin
   if (Bits<>4) or TopDown then begin
    exit;
   end;
  end;
  BMPCompressionBitFields,BMPCompressionAlphaBitFields:begin
   if (Bits<>16) and (Bits<>32) then begin
    exit;
   end;
  end;
  else begin
   exit;
  end;
 end;

 // Channel masks: explicit for bit fields, inside the header from version 2 on and behind a plain info header
 // otherwise; without bit fields 16 bits are 5-5-5 and the fourth byte of 32 bits is unused
 if (Compression=BMPCompressionBitFields) or (Compression=BMPCompressionAlphaBitFields) then begin
  if InfoSize>BMPInfoHeaderSize then begin
   MaskOffset:=BMPHeaderMaskOffset;
  end else begin
   MaskOffset:=BMPFileHeaderSize+InfoSize;
  end;
  if (Compression=BMPCompressionAlphaBitFields) or (InfoSize>=BMPV3HeaderSize) then begin
   MaskCount:=4;
  end else begin
   MaskCount:=3;
  end;
  if (MaskOffset+(MaskCount*4))>aDataSize then begin
   exit;
  end;
  BMPSetupChannel(Red,BMPRead32(Bytes,MaskOffset));
  BMPSetupChannel(Green,BMPRead32(Bytes,MaskOffset+4));
  BMPSetupChannel(Blue,BMPRead32(Bytes,MaskOffset+8));
  if MaskCount=4 then begin
   BMPSetupChannel(Alpha,BMPRead32(Bytes,MaskOffset+12));
  end else begin
   BMPSetupChannel(Alpha,0);
  end;
 end else if Bits=16 then begin
  BMPSetupChannel(Red,$7c00);
  BMPSetupChannel(Green,$03e0);
  BMPSetupChannel(Blue,$001f);
  BMPSetupChannel(Alpha,0);
 end else begin
  BMPSetupChannel(Red,$00ff0000);
  BMPSetupChannel(Green,$0000ff00);
  BMPSetupChannel(Blue,$000000ff);
  BMPSetupChannel(Alpha,0);
 end;

 // Palette behind the header for up to eight bits; entries missing from the file and indices past the palette are
 // black
 FillChar(Palette,SizeOf(TPasLLMBMPPalette),#0);
 if Bits<=8 then begin
  PaletteCount:=1 shl Bits;
  if (ColorsUsed>0) and (ColorsUsed<PaletteCount) then begin
   PaletteCount:=ColorsUsed;
  end;
  PaletteOffset:=BMPFileHeaderSize+InfoSize;
  Available:=(aDataSize-PaletteOffset) div PaletteEntrySize;
  if PaletteCount>Available then begin
   PaletteCount:=Available;
  end;
  for PaletteIndex:=0 to PaletteCount-1 do begin
   Position:=PaletteOffset+(PaletteIndex*PaletteEntrySize);
   Entry:=@Palette[PaletteIndex];
   Entry^.Blue:=Bytes^[Position];
   Entry^.Green:=Bytes^[Position+1];
   Entry^.Red:=Bytes^[Position+2];
  end;
 end;

 aImageWidth:=Width;
 aImageHeight:=Height;
 if aHeaderOnly then begin
  result:=true;
  exit;
 end;

 SetLength(aImageData,(TPasLLMSizeInt(Width)*TPasLLMSizeInt(Height))*4);
 Target:=@aImageData[0];

 if (Compression=BMPCompressionRLE8) or (Compression=BMPCompressionRLE4) then begin

  // Run-length data expands into palette indices; pixels that no run reaches keep index 0
  SetLength(Indices,TPasLLMSizeInt(Width)*TPasLLMSizeInt(Height));
  FillChar(Indices[0],length(Indices),#0);
  Position:=DataOffset;
  ColumnIndex:=0;
  RowIndex:=0;
  Finished:=false;
  while (not Finished) and ((Position+1)<aDataSize) and (RowIndex<Height) do begin

   Count:=Bytes^[Position];
   Value:=Bytes^[Position+1];
   inc(Position,2);

   if Count>0 then begin

    // Encoded run: one index, or two alternating indices for RLE4, clipped at the end of the row
    for RunIndex:=0 to Count-1 do begin
     if ColumnIndex<Width then begin
      if Compression=BMPCompressionRLE8 then begin
       Indices[(TPasLLMSizeInt(RowIndex)*Width)+ColumnIndex]:=Value;
      end else if (RunIndex and 1)=0 then begin
       Indices[(TPasLLMSizeInt(RowIndex)*Width)+ColumnIndex]:=Value shr 4;
      end else begin
       Indices[(TPasLLMSizeInt(RowIndex)*Width)+ColumnIndex]:=Value and $0f;
      end;
      inc(ColumnIndex);
     end;
    end;

   end else begin

    case Value of
     0:begin
      // End of line
      ColumnIndex:=0;
      inc(RowIndex);
     end;
     1:begin
      // End of bitmap
      Finished:=true;
     end;
     2:begin
      // Delta: skip right and up
      if (Position+1)>=aDataSize then begin
       Finished:=true;
      end else begin
       inc(ColumnIndex,Bytes^[Position]);
       inc(RowIndex,Bytes^[Position+1]);
       inc(Position,2);
      end;
     end;
     else begin

      // Absolute run of literal indices, padded to an even byte count
      Count:=Value;
      if Compression=BMPCompressionRLE8 then begin
       ByteCount:=Count;
      end else begin
       ByteCount:=(Count+1) shr 1;
      end;
      if (Position+ByteCount)>aDataSize then begin
       Finished:=true;
      end else begin
       for RunIndex:=0 to Count-1 do begin
        if ColumnIndex<Width then begin
         if Compression=BMPCompressionRLE8 then begin
          Indices[(TPasLLMSizeInt(RowIndex)*Width)+ColumnIndex]:=Bytes^[Position+RunIndex];
         end else if (RunIndex and 1)=0 then begin
          Indices[(TPasLLMSizeInt(RowIndex)*Width)+ColumnIndex]:=Bytes^[Position+(RunIndex shr 1)] shr 4;
         end else begin
          Indices[(TPasLLMSizeInt(RowIndex)*Width)+ColumnIndex]:=Bytes^[Position+(RunIndex shr 1)] and $0f;
         end;
         inc(ColumnIndex);
        end;
       end;
       inc(Position,ByteCount+(ByteCount and 1));
      end;

     end;
    end;

   end;

  end;

  // Rows of the run-length data count from the bottom
  for RowIndex:=0 to Height-1 do begin
   TargetOffset:=(TPasLLMSizeInt((Height-1)-RowIndex)*Width)*4;
   for ColumnIndex:=0 to Width-1 do begin
    Entry:=@Palette[Indices[(TPasLLMSizeInt(RowIndex)*Width)+ColumnIndex]];
    Target^[TargetOffset]:=Entry^.Red;
    Target^[TargetOffset+1]:=Entry^.Green;
    Target^[TargetOffset+2]:=Entry^.Blue;
    Target^[TargetOffset+3]:=255;
    inc(TargetOffset,4);
   end;
  end;

 end else begin

  // Uncompressed rows are padded to four bytes and must lie completely inside the data
  RowSizeValue:=(((TPasLLMInt64(Width)*Bits)+31) shr 5) shl 2;
  if (DataOffset+(RowSizeValue*Height))>aDataSize then begin
   aImageData:=nil;
   exit;
  end;
  RowSize:=RowSizeValue;

  // Indexed depths pack several pixels into a byte, the leftmost in the high bits
  if Bits<=8 then begin
   PixelsPerByte:=8 div Bits;
   IndexMask:=(1 shl Bits)-1;
  end else begin
   PixelsPerByte:=1;
   IndexMask:=0;
  end;
  for RowIndex:=0 to Height-1 do begin

   RowOffset:=DataOffset+(RowSize*RowIndex);
   if TopDown then begin
    ImageRow:=RowIndex;
   end else begin
    ImageRow:=(Height-1)-RowIndex;
   end;
   TargetOffset:=(TPasLLMSizeInt(ImageRow)*Width)*4;

   for ColumnIndex:=0 to Width-1 do begin
    case Bits of
     1,2,4,8:begin
      Value:=(Bytes^[RowOffset+(ColumnIndex div PixelsPerByte)] shr ((8-Bits)-((ColumnIndex mod PixelsPerByte)*Bits))) and IndexMask;
      Entry:=@Palette[Value];
      Target^[TargetOffset]:=Entry^.Red;
      Target^[TargetOffset+1]:=Entry^.Green;
      Target^[TargetOffset+2]:=Entry^.Blue;
      Target^[TargetOffset+3]:=255;
     end;
     16:begin
      PixelWord:=BMPRead16(Bytes,RowOffset+(ColumnIndex*2));
      Target^[TargetOffset]:=BMPExtractChannel(Red,PixelWord,0);
      Target^[TargetOffset+1]:=BMPExtractChannel(Green,PixelWord,0);
      Target^[TargetOffset+2]:=BMPExtractChannel(Blue,PixelWord,0);
      Target^[TargetOffset+3]:=BMPExtractChannel(Alpha,PixelWord,255);
     end;
     24:begin
      Position:=RowOffset+(ColumnIndex*3);
      Target^[TargetOffset]:=Bytes^[Position+2];
      Target^[TargetOffset+1]:=Bytes^[Position+1];
      Target^[TargetOffset+2]:=Bytes^[Position];
      Target^[TargetOffset+3]:=255;
     end;
     else begin
      PixelWord:=BMPRead32(Bytes,RowOffset+(ColumnIndex*4));
      Target^[TargetOffset]:=BMPExtractChannel(Red,PixelWord,0);
      Target^[TargetOffset+1]:=BMPExtractChannel(Green,PixelWord,0);
      Target^[TargetOffset+2]:=BMPExtractChannel(Blue,PixelWord,0);
      Target^[TargetOffset+3]:=BMPExtractChannel(Alpha,PixelWord,255);
     end;
    end;
    inc(TargetOffset,4);
   end;

  end;

 end;

 result:=true;

end;

function PasLLMSaveBMPImage(const aImageData:TPasLLMPointer;const aImageWidth,aImageHeight:TPasLLMInt32;
                            out aDestData:TPasLLMUInt8DynamicArray):boolean;
var Source,Bytes:PPasLLMUInt8Array;
    FileSizeValue:TPasLLMInt64;
    PixelCount,PixelIndex,HeaderSize,DataOffset,RowSize,FileSize,SourceOffset,TargetOffset:TPasLLMSizeInt;
    RowIndex,ColumnIndex:TPasLLMInt32;
    Opaque:boolean;
begin

 result:=false;
 aDestData:=nil;
 if (not assigned(aImageData)) or (aImageWidth<=0) or (aImageHeight<=0) or
    ((TPasLLMInt64(aImageWidth)*aImageHeight)>BMPPixelsMaximum) then begin
  exit;
 end;
 Source:=aImageData;

 // Opaque images need no alpha channel
 PixelCount:=TPasLLMSizeInt(aImageWidth)*TPasLLMSizeInt(aImageHeight);
 Opaque:=true;
 for PixelIndex:=0 to PixelCount-1 do begin
  if Source^[(PixelIndex*4)+3]<>255 then begin
   Opaque:=false;
   break;
  end;
 end;

 // Layout: file header, info header, rows padded to four bytes from the bottom up
 if Opaque then begin
  HeaderSize:=BMPInfoHeaderSize;
  RowSize:=(((TPasLLMSizeInt(aImageWidth)*3)+3) shr 2) shl 2;
 end else begin
  HeaderSize:=BMPV5HeaderSize;
  RowSize:=TPasLLMSizeInt(aImageWidth)*4;
 end;
 DataOffset:=BMPFileHeaderSize+HeaderSize;
 FileSizeValue:=DataOffset+(TPasLLMInt64(RowSize)*aImageHeight);
 if FileSizeValue>TPasLLMInt64(high(TPasLLMInt32)) then begin
  exit;
 end;
 FileSize:=FileSizeValue;
 SetLength(aDestData,FileSize);
 FillChar(aDestData[0],FileSize,#0);
 Bytes:=@aDestData[0];

 // File header
 Bytes^[0]:=ord('B');
 Bytes^[1]:=ord('M');
 BMPWrite32(Bytes,2,TPasLLMUInt32(FileSize));
 BMPWrite32(Bytes,10,TPasLLMUInt32(DataOffset));

 // Info header; the version 5 header adds bit fields with an alpha mask and the sRGB color space
 BMPWrite32(Bytes,14,TPasLLMUInt32(HeaderSize));
 BMPWrite32(Bytes,18,TPasLLMUInt32(aImageWidth));
 BMPWrite32(Bytes,22,TPasLLMUInt32(aImageHeight));
 BMPWrite16(Bytes,26,1);
 BMPWrite32(Bytes,38,BMPPixelsPerMeter);
 BMPWrite32(Bytes,42,BMPPixelsPerMeter);
 BMPWrite32(Bytes,34,TPasLLMUInt32(RowSize*aImageHeight));
 if Opaque then begin
  BMPWrite16(Bytes,28,24);
  BMPWrite32(Bytes,30,BMPCompressionRGB);
 end else begin
  BMPWrite16(Bytes,28,32);
  BMPWrite32(Bytes,30,BMPCompressionBitFields);
  BMPWrite32(Bytes,BMPHeaderMaskOffset,$00ff0000);
  BMPWrite32(Bytes,BMPHeaderMaskOffset+4,$0000ff00);
  BMPWrite32(Bytes,BMPHeaderMaskOffset+8,$000000ff);
  BMPWrite32(Bytes,BMPHeaderMaskOffset+12,TPasLLMUInt32($ff000000));
  BMPWrite32(Bytes,BMPHeaderMaskOffset+16,BMPColorSpaceSRGB);
  BMPWrite32(Bytes,BMPFileHeaderSize+108,BMPIntentImages);
 end;

 // Pixels as BGR or BGRA, the last image row first
 for RowIndex:=0 to aImageHeight-1 do begin
  SourceOffset:=(TPasLLMSizeInt(RowIndex)*aImageWidth)*4;
  TargetOffset:=DataOffset+(RowSize*((aImageHeight-1)-RowIndex));
  for ColumnIndex:=0 to aImageWidth-1 do begin
   Bytes^[TargetOffset]:=Source^[SourceOffset+2];
   Bytes^[TargetOffset+1]:=Source^[SourceOffset+1];
   Bytes^[TargetOffset+2]:=Source^[SourceOffset];
   if Opaque then begin
    inc(TargetOffset,3);
   end else begin
    Bytes^[TargetOffset+3]:=Source^[SourceOffset+3];
    inc(TargetOffset,4);
   end;
   inc(SourceOffset,4);
  end;
 end;

 result:=true;

end;

end.
