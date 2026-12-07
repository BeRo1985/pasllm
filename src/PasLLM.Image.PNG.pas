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
unit PasLLM.Image.PNG;
{$i PasLLM.inc}

// libpng decodes on FPC for Android on ARM, where it comes with the system. Everywhere else, and with
// PasLLMPureImageCodecs, the Pascal decoder below is used. The encoder is always the Pascal one.
{$if (not defined(PasLLMPureImageCodecs)) and ((defined(fpc) and defined(Android)) and defined(cpuarm))}
 {$define PasLLMPNGExternalLibrary}
{$ifend}

interface

uses PasLLM.Types;

type // Layout of the pixels of a decoded or encoded image: red, green, blue and straight alpha with eight or sixteen
     // bits per channel, the sixteen bit channels in host byte order, rows from top to bottom
     TPasLLMPNGPixelFormat=
      (
       Unknown,
       R8G8B8A8,
       R16G16B16A16
      );

     PPasLLMPNGPixelFormat=^TPasLLMPNGPixelFormat;

// Decodes a PNG stream. Images with sixteen bits per sample give R16G16B16A16, all others R8G8B8A8, with palettes,
// gray levels and transparency expanded. With aHeaderOnly only the size and the pixel format are read. Malformed
// or unsupported data gives false and an empty result.
function PasLLMLoadPNGImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean;out aPixelFormat:TPasLLMPNGPixelFormat):boolean;

// Encodes pixels in R8G8B8A8 or R16G16B16A16 as an RGBA PNG stream of the same depth. aFast skips the choice of
// the row filters and compresses with the fastest mode.
function PasLLMSavePNGImage(const aImageData:TPasLLMPointer;const aImageWidth,aImageHeight:TPasLLMInt32;out aDestData:TPasLLMUInt8DynamicArray;const aImagePixelFormat:TPasLLMPNGPixelFormat=TPasLLMPNGPixelFormat.R8G8B8A8;const aFast:boolean=false):boolean;

implementation

uses {$ifdef PasLLMPNGExternalLibrary}
      PasLLM.Image.PNG.ExternalLibrary,
     {$endif}
     SysUtils,
     Math,
     PasLLM.Compression.Deflate;

// The eight bytes every PNG stream starts with
const PNGSignature:array[0..7] of TPasLLMUInt8=
       (
        $89,$50,$4e,$47,$0d,$0a,$1a,$0a
       );

// The CRC-32 of the PNG chunks, four bits at a time
function CRC32(const aData:TPasLLMPointer;const aLength:TPasLLMSizeInt):TPasLLMUInt32;
const CRC32Table:array[0..15] of TPasLLMUInt32=
       (
        $00000000,$1db71064,$3b6e20c8,$26d930ac,
        $76dc4190,$6b6b51f4,$4db26158,$5005713c,
        $edb88320,$f00f9344,$d6d6a3e8,$cb61b38c,
        $9b64c2b0,$86d3d2d4,$a00ae278,$bdbdf21c
       );
var Data:PPasLLMUInt8;
    Index:TPasLLMSizeInt;
begin
 if aLength=0 then begin
  result:=0;
 end else begin
  Data:=aData;
  result:=$ffffffff;
  for Index:=1 to aLength do begin
   result:=result xor Data^;
   result:=CRC32Table[result and $f] xor (result shr 4);
   result:=CRC32Table[result and $f] xor (result shr 4);
   inc(Data);
  end;
  result:=result xor $ffffffff;
 end;
end;

// The predictor of the Paeth filter: the neighbour closest to left + above - upper left
function Paeth(const aLeft,aAbove,aUpperLeft:TPasLLMInt32):TPasLLMInt32;
var Estimate,DistanceLeft,DistanceAbove,DistanceUpperLeft:TPasLLMInt32;
begin
 Estimate:=(aLeft+aAbove)-aUpperLeft;
 DistanceLeft:=abs(Estimate-aLeft);
 DistanceAbove:=abs(Estimate-aAbove);
 DistanceUpperLeft:=abs(Estimate-aUpperLeft);
 if (DistanceLeft<=DistanceAbove) and (DistanceLeft<=DistanceUpperLeft) then begin
  result:=aLeft;
 end else if DistanceAbove<=DistanceUpperLeft then begin
  result:=aAbove;
 end else begin
  result:=aUpperLeft;
 end;
end;

{$ifdef PasLLMPNGExternalLibrary}
type // The memory stream libpng reads from
     TPasLLMPNGExternalStream=record
      Data:PPasLLMUInt8Array;
      Size:TPasLLMSizeInt;
      Position:TPasLLMSizeInt;
     end;

     PPasLLMPNGExternalStream=^TPasLLMPNGExternalStream;

     // Row starts handed to libpng
     TPasLLMPNGExternalRows=array of png_bytep;

     // Raised by the error callback, so libpng never returns from an error into code that expects success
     EPasLLMPNGExternal=class(Exception);

// Hands libpng the next bytes of the memory stream; reading beyond its end is an error
procedure PNGExternalReadData(aPNG:png_structp;aOutData:png_bytep;aBytes:png_size_t); cdecl;
var Stream:PPasLLMPNGExternalStream;
begin
 Stream:=png_get_io_ptr(aPNG);
 if TPasLLMSizeInt(aBytes)>(Stream^.Size-Stream^.Position) then begin
  png_error(aPNG,'Read beyond the end of the PNG data');
 end;
 Move(Stream^.Data^[Stream^.Position],aOutData^,aBytes);
 inc(Stream^.Position,aBytes);
end;

// Turns an error of libpng into an exception, the callback must not return
procedure PNGExternalError(aPNG:png_structp;aMessage:png_const_charp); cdecl;
begin
 raise EPasLLMPNGExternal.Create(string(aMessage));
end;

// Warnings of libpng are not reported
procedure PNGExternalWarning(aPNG:png_structp;aMessage:png_const_charp); cdecl;
begin
end;
{$else}
type // A palette entry with the alpha of the tRNS chunk
     TPasLLMPNGPaletteEntry=record
      Red:TPasLLMUInt8;
      Green:TPasLLMUInt8;
      Blue:TPasLLMUInt8;
      Alpha:TPasLLMUInt8;
     end;

     PPasLLMPNGPaletteEntry=^TPasLLMPNGPaletteEntry;

     TPasLLMPNGPalette=array of TPasLLMPNGPaletteEntry;

     // Raised inside the decoder for every malformed stream, turned into false by PasLLMLoadPNGImage
     EPasLLMPNG=class(Exception);
{$endif}

function PasLLMLoadPNGImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt;out aImageData:TPasLLMUInt8DynamicArray;out aImageWidth,aImageHeight:TPasLLMInt32;const aHeaderOnly:boolean;out aPixelFormat:TPasLLMPNGPixelFormat):boolean;
{$ifdef PasLLMPNGExternalLibrary}
var PNG:png_structp;
    Info:png_infop;
    Stream:TPasLLMPNGExternalStream;
    Width,Height,RowBytes:png_uint_32;
    BitDepth,ColorType:longint;
    PixelBytes,RowIndex:TPasLLMSizeInt;
    Rows:TPasLLMPNGExternalRows;
begin

 result:=false;
 aImageData:=nil;
 aImageWidth:=0;
 aImageHeight:=0;
 aPixelFormat:=TPasLLMPNGPixelFormat.Unknown;
 if ((not assigned(aData)) or (aDataSize<8)) or (png_sig_cmp(aData,0,8)<>0) then begin
  exit;
 end;

 // Errors come back as exceptions from the callback
 PNG:=png_create_read_struct(PNG_LIBPNG_VER_STRING,nil,PNGExternalError,PNGExternalWarning);
 if not assigned(PNG) then begin
  exit;
 end;
 Info:=png_create_info_struct(PNG);
 if not assigned(Info) then begin
  png_destroy_read_struct(@PNG,nil,nil);
  exit;
 end;

 try
  try

   // Header
   Stream.Data:=aData;
   Stream.Size:=aDataSize;
   Stream.Position:=0;
   png_set_read_fn(PNG,@Stream,PNGExternalReadData);
   png_read_info(PNG,Info);
   Width:=0;
   Height:=0;
   BitDepth:=0;
   ColorType:=-1;
   if png_get_IHDR(PNG,Info,@Width,@Height,@BitDepth,@ColorType,nil,nil,nil)<>1 then begin
    exit;
   end;
   if ((not (ColorType in [PNG_COLOR_TYPE_GRAY,
                           PNG_COLOR_TYPE_GRAY_ALPHA,
                           PNG_COLOR_TYPE_PALETTE,
                           PNG_COLOR_TYPE_RGB,
                           PNG_COLOR_TYPE_RGBA])) or
       ((Width=0) or (Height=0))) or
      ((Width>(1 shl 24)) or (Height>(1 shl 24))) then begin
    exit;
   end;
   aImageWidth:=Width;
   aImageHeight:=Height;
   if BitDepth=16 then begin
    aPixelFormat:=TPasLLMPNGPixelFormat.R16G16B16A16;
    PixelBytes:=8;
   end else begin
    aPixelFormat:=TPasLLMPNGPixelFormat.R8G8B8A8;
    PixelBytes:=4;
   end;
   if aHeaderOnly then begin
    result:=true;
    exit;
   end;

   // Let libpng expand everything to RGBA, sixteen bit samples in host byte order, interlace resolved
   png_set_packing(PNG);
   if ((ColorType=PNG_COLOR_TYPE_PALETTE) or
       ((ColorType=PNG_COLOR_TYPE_GRAY) and (BitDepth<8))) or
      (png_get_valid(PNG,Info,PNG_INFO_tRNS)=PNG_INFO_tRNS) then begin
    png_set_expand(PNG);
   end;
   png_set_gray_to_rgb(PNG);
   png_set_filler(PNG,$ffff,PNG_FILLER_AFTER);
   {$ifdef LITTLE_ENDIAN}
   if BitDepth=16 then begin
    png_set_swap(PNG);
   end;
   {$endif}
   png_set_interlace_handling(PNG);
   png_read_update_info(PNG,Info);

   // The rows go straight into the result
   RowBytes:=png_get_rowbytes(PNG,Info);
   if TPasLLMSizeInt(RowBytes)<>(TPasLLMSizeInt(Width)*PixelBytes) then begin
    exit;
   end;
   SetLength(aImageData,TPasLLMSizeInt(RowBytes)*Height);
   SetLength(Rows,Height);
   for RowIndex:=0 to TPasLLMSizeInt(Height)-1 do begin
    Rows[RowIndex]:=@aImageData[RowIndex*TPasLLMSizeInt(RowBytes)];
   end;
   png_read_image(PNG,@Rows[0]);
   png_read_end(PNG,Info);
   result:=true;

  except
   on EPasLLMPNGExternal do begin
    result:=false;
   end;
  end;
 finally
  png_destroy_read_struct(@PNG,@Info,nil);
  if not result then begin
   aImageData:=nil;
   aImageWidth:=0;
   aImageHeight:=0;
   aPixelFormat:=TPasLLMPNGPixelFormat.Unknown;
  end;
 end;

end;
{$else}
// Chunk types as big-endian numbers
const ChunkCgBI=TPasLLMUInt32($43674249);
      ChunkIHDR=TPasLLMUInt32($49484452);
      ChunkPLTE=TPasLLMUInt32($504c5445);
      ChunktRNS=TPasLLMUInt32($74524e53);
      ChunkIDAT=TPasLLMUInt32($49444154);
      ChunkIEND=TPasLLMUInt32($49454e44);

      // Start column and row of the seven Adam7 passes, entry zero for images without interlace
      StartPoints:array[0..7,0..1] of TPasLLMInt32=
       (
        (0,0),
        (0,0),
        (4,0),
        (0,4),
        (2,0),
        (0,2),
        (1,0),
        (0,1)
       );

      // Column and row steps of the seven Adam7 passes, entry zero for images without interlace
      Delta:array[0..7,0..1] of TPasLLMInt32=
       (
        (1,1),
        (8,8),
        (8,8),
        (4,8),
        (4,4),
        (2,4),
        (2,2),
        (1,2)
       );

var Data:PPasLLMUInt8Array;
    Width,Height,BitDepth,ColorType,Interlace,Channels,BitsPerPixel,FilterWidth,OutputBytes,
    StartX,DeltaX,PassWidth:TPasLLMInt32;
    SampleScale:TPasLLMUInt32;
    Palette:TPasLLMPNGPalette;
    HasTransparentKey:boolean;
    TransparentKey:array[0..2] of TPasLLMUInt32;

 // Gives up on the stream
 procedure RaiseError;
 begin
  raise EPasLLMPNG.Create('Invalid or corrupt PNG stream');
 end;

 // A big-endian 32 bit value of the input
 function GetU32(const aPosition:TPasLLMSizeInt):TPasLLMUInt32;
 begin
  result:=(((TPasLLMUInt32(Data^[aPosition]) shl 24) or (TPasLLMUInt32(Data^[aPosition+1]) shl 16)) or
           (TPasLLMUInt32(Data^[aPosition+2]) shl 8)) or Data^[aPosition+3];
 end;

 // A big-endian 16 bit value of the input
 function GetU16(const aPosition:TPasLLMSizeInt):TPasLLMUInt32;
 begin
  result:=(TPasLLMUInt32(Data^[aPosition]) shl 8) or Data^[aPosition+1];
 end;

 // The sample with index aIndex of an unfiltered row, in the bit depth of the image
 function GetSample(const aRow:PPasLLMUInt8Array;const aIndex:TPasLLMSizeInt):TPasLLMUInt32;
 begin
  case BitDepth of
   1:begin
    result:=(aRow^[aIndex shr 3] shr (7-(aIndex and 7))) and 1;
   end;
   2:begin
    result:=(aRow^[aIndex shr 2] shr (6-((aIndex and 3) shl 1))) and 3;
   end;
   4:begin
    result:=(aRow^[aIndex shr 1] shr (4-((aIndex and 1) shl 2))) and 15;
   end;
   8:begin
    result:=aRow^[aIndex];
   end;
   else begin
    result:=(TPasLLMUInt32(aRow^[aIndex shl 1]) shl 8) or aRow^[(aIndex shl 1)+1];
   end;
  end;
 end;

 // Stores one pixel given in sixteen bit channels; eight bit output keeps the upper byte
 procedure PutPixel(const aOffset:TPasLLMSizeInt;const aRed,aGreen,aBlue,aAlpha:TPasLLMUInt32);
 var Pixel:PPasLLMUInt16Array;
 begin
  if OutputBytes=8 then begin
   Pixel:=@aImageData[aOffset];
   Pixel^[0]:=aRed;
   Pixel^[1]:=aGreen;
   Pixel^[2]:=aBlue;
   Pixel^[3]:=aAlpha;
  end else begin
   aImageData[aOffset]:=aRed shr 8;
   aImageData[aOffset+1]:=aGreen shr 8;
   aImageData[aOffset+2]:=aBlue shr 8;
   aImageData[aOffset+3]:=aAlpha shr 8;
  end;
 end;

 // Converts an unfiltered row of a pass into output pixels
 procedure HandleScanLine(const aRow:PPasLLMUInt8Array;const aY:TPasLLMInt32);
 var ColumnIndex:TPasLLMInt32;
     Offset,SampleIndex,Step:TPasLLMSizeInt;
     Red,Green,Blue,Alpha,Gray:TPasLLMUInt32;
     Entry:PPasLLMPNGPaletteEntry;
 begin

  // Eight bit RGBA, and RGB without a transparent color, the common cases, go straight through
  if (BitDepth=8) and ((ColorType=6) or ((ColorType=2) and (not HasTransparentKey))) then begin
   Offset:=((TPasLLMSizeInt(aY)*Width)+StartX)*4;
   Step:=TPasLLMSizeInt(DeltaX)*4;
   SampleIndex:=0;
   for ColumnIndex:=0 to PassWidth-1 do begin
    aImageData[Offset]:=aRow^[SampleIndex];
    aImageData[Offset+1]:=aRow^[SampleIndex+1];
    aImageData[Offset+2]:=aRow^[SampleIndex+2];
    if ColorType=6 then begin
     aImageData[Offset+3]:=aRow^[SampleIndex+3];
    end else begin
     aImageData[Offset+3]:=255;
    end;
    inc(SampleIndex,Channels);
    inc(Offset,Step);
   end;
   exit;
  end;

  for ColumnIndex:=0 to PassWidth-1 do begin

   SampleIndex:=TPasLLMSizeInt(ColumnIndex)*Channels;
   Offset:=((TPasLLMSizeInt(aY)*Width)+(StartX+(TPasLLMSizeInt(ColumnIndex)*DeltaX)))*OutputBytes;
   case ColorType of

    0:begin
     // Gray, transparent where the raw sample equals the key
     Gray:=GetSample(aRow,SampleIndex);
     if HasTransparentKey and (Gray=TransparentKey[0]) then begin
      Alpha:=0;
     end else begin
      Alpha:=$ffff;
     end;
     Gray:=Gray*SampleScale;
     PutPixel(Offset,Gray,Gray,Gray,Alpha);
    end;

    2:begin
     // RGB, transparent where all three raw samples equal the key
     Red:=GetSample(aRow,SampleIndex);
     Green:=GetSample(aRow,SampleIndex+1);
     Blue:=GetSample(aRow,SampleIndex+2);
     if HasTransparentKey and
        (((Red=TransparentKey[0]) and (Green=TransparentKey[1])) and (Blue=TransparentKey[2])) then begin
      Alpha:=0;
     end else begin
      Alpha:=$ffff;
     end;
     PutPixel(Offset,Red*SampleScale,Green*SampleScale,Blue*SampleScale,Alpha);
    end;

    3:begin
     // Palette index; indices beyond the palette give transparent black
     Gray:=GetSample(aRow,SampleIndex);
     if Gray<TPasLLMUInt32(length(Palette)) then begin
      Entry:=@Palette[Gray];
      PutPixel(Offset,
               TPasLLMUInt32(Entry^.Red)*$101,
               TPasLLMUInt32(Entry^.Green)*$101,
               TPasLLMUInt32(Entry^.Blue)*$101,
               TPasLLMUInt32(Entry^.Alpha)*$101);
     end else begin
      PutPixel(Offset,0,0,0,0);
     end;
    end;

    4:begin
     // Gray and alpha
     Gray:=GetSample(aRow,SampleIndex)*SampleScale;
     Alpha:=GetSample(aRow,SampleIndex+1)*SampleScale;
     PutPixel(Offset,Gray,Gray,Gray,Alpha);
    end;

    6:begin
     // RGB and alpha
     PutPixel(Offset,
              GetSample(aRow,SampleIndex)*SampleScale,
              GetSample(aRow,SampleIndex+1)*SampleScale,
              GetSample(aRow,SampleIndex+2)*SampleScale,
              GetSample(aRow,SampleIndex+3)*SampleScale);
    end;

    else begin
     RaiseError;
    end;

   end;

  end;
 end;

 // Reverses the filter of a row in place, aPrevious is the unfiltered row above or zeros
 procedure Unfilter(const aFilter:TPasLLMUInt32;const aCurrent,aPrevious:PPasLLMUInt8Array;const aLength:TPasLLMInt32);
 var Index:TPasLLMInt32;
 begin
  case aFilter of
   0:begin
    // None
   end;
   1:begin
    // Sub
    for Index:=FilterWidth to aLength-1 do begin
     aCurrent^[Index]:=(aCurrent^[Index]+aCurrent^[Index-FilterWidth]) and $ff;
    end;
   end;
   2:begin
    // Up
    for Index:=0 to aLength-1 do begin
     aCurrent^[Index]:=(aCurrent^[Index]+aPrevious^[Index]) and $ff;
    end;
   end;
   3:begin
    // Average
    for Index:=0 to aLength-1 do begin
     if Index<FilterWidth then begin
      aCurrent^[Index]:=(aCurrent^[Index]+(aPrevious^[Index] shr 1)) and $ff;
     end else begin
      aCurrent^[Index]:=(aCurrent^[Index]+((TPasLLMInt32(aCurrent^[Index-FilterWidth])+aPrevious^[Index]) shr 1)) and $ff;
     end;
    end;
   end;
   4:begin
    // Paeth
    for Index:=0 to aLength-1 do begin
     if Index<FilterWidth then begin
      aCurrent^[Index]:=(aCurrent^[Index]+aPrevious^[Index]) and $ff;
     end else begin
      aCurrent^[Index]:=(aCurrent^[Index]+Paeth(aCurrent^[Index-FilterWidth],aPrevious^[Index],aPrevious^[Index-FilterWidth])) and $ff;
     end;
    end;
   end;
   else begin
    RaiseError;
   end;
  end;
 end;

 // Apple's variant stores BGRA with premultiplied alpha: swap red and blue and undo the premultiplication
 procedure CgBISwapBGRToRGBAndUnpremultiply;
 var PixelIndex,PixelCount:TPasLLMSizeInt;
     AlphaAnd,Alpha,Blue:TPasLLMUInt32;
     Pixel8:PPasLLMUInt8Array;
     Pixel16:PPasLLMUInt16Array;
     Unpremultiply:boolean;
 begin
  PixelCount:=TPasLLMSizeInt(Width)*Height;
  if OutputBytes=8 then begin

   // Sixteen bit channels
   AlphaAnd:=$ffff;
   for PixelIndex:=0 to PixelCount-1 do begin
    Pixel16:=@aImageData[PixelIndex*8];
    AlphaAnd:=AlphaAnd and Pixel16^[3];
   end;
   Unpremultiply:=(((ColorType and 4)<>0) or (AlphaAnd<>$ffff)) or HasTransparentKey;
   for PixelIndex:=0 to PixelCount-1 do begin
    Pixel16:=@aImageData[PixelIndex*8];
    Alpha:=Pixel16^[3];
    Blue:=Pixel16^[2];
    if Unpremultiply and (Alpha<>0) then begin
     Pixel16^[2]:=Min((TPasLLMUInt32(Pixel16^[0])*TPasLLMUInt32($ffff)) div Alpha,TPasLLMUInt32($ffff));
     Pixel16^[0]:=Min((Blue*TPasLLMUInt32($ffff)) div Alpha,TPasLLMUInt32($ffff));
     Pixel16^[1]:=Min((TPasLLMUInt32(Pixel16^[1])*TPasLLMUInt32($ffff)) div Alpha,TPasLLMUInt32($ffff));
    end else begin
     Pixel16^[2]:=Pixel16^[0];
     Pixel16^[0]:=Blue;
    end;
   end;

  end else begin

   // Eight bit channels
   AlphaAnd:=$ff;
   for PixelIndex:=0 to PixelCount-1 do begin
    AlphaAnd:=AlphaAnd and aImageData[(PixelIndex*4)+3];
   end;
   Unpremultiply:=(((ColorType and 4)<>0) or (AlphaAnd<>$ff)) or HasTransparentKey;
   for PixelIndex:=0 to PixelCount-1 do begin
    Pixel8:=@aImageData[PixelIndex*4];
    Alpha:=Pixel8^[3];
    Blue:=Pixel8^[2];
    if Unpremultiply and (Alpha<>0) then begin
     Pixel8^[2]:=Min((TPasLLMUInt32(Pixel8^[0])*255) div Alpha,TPasLLMUInt32(255));
     Pixel8^[0]:=Min((Blue*255) div Alpha,TPasLLMUInt32(255));
     Pixel8^[1]:=Min((TPasLLMUInt32(Pixel8^[1])*255) div Alpha,TPasLLMUInt32(255));
    end else begin
     Pixel8^[2]:=Pixel8^[0];
     Pixel8^[0]:=Blue;
    end;
   end;

  end;
 end;

var Position,ChunkData,CompressedCount,Required,DecompressPosition,LineLength,MaximumLineLength:TPasLLMSizeInt;
    ChunkLength,ChunkType,Compression,Filter,LineFilter:TPasLLMUInt32;
    PassIndex,StartPass,EndPass,StartY,DeltaY,PassHeight,RowIndex,EntryIndex:TPasLLMInt32;
    HeaderSeen,PaletteSeen,DataSeen,CgBI,Finished:boolean;
    Compressed,Decompressed,CurrentLine,PreviousLine,SwitchLine:TPasLLMUInt8DynamicArray;
    Entry:PPasLLMPNGPaletteEntry;
begin

 result:=false;
 aImageData:=nil;
 aImageWidth:=0;
 aImageHeight:=0;
 aPixelFormat:=TPasLLMPNGPixelFormat.Unknown;
 if ((not assigned(aData)) or (aDataSize<8)) or (not CompareMem(aData,@PNGSignature[0],8)) then begin
  exit;
 end;

 Data:=aData;
 Width:=0;
 Height:=0;
 BitDepth:=0;
 ColorType:=0;
 Interlace:=0;
 Channels:=0;
 OutputBytes:=4;
 SampleScale:=0;
 Palette:=nil;
 HasTransparentKey:=false;
 HeaderSeen:=false;
 PaletteSeen:=false;
 DataSeen:=false;
 CgBI:=false;
 Finished:=false;
 Compressed:=nil;
 CompressedCount:=0;
 try

  Position:=8;
  while (aDataSize-Position)>=12 do begin

   // Length, type, data and CRC of the chunk have to lie within the input, and the CRC has to match
   ChunkLength:=GetU32(Position);
   if TPasLLMInt64(ChunkLength)>(TPasLLMInt64(aDataSize-Position)-12) then begin
    RaiseError;
   end;
   ChunkType:=GetU32(Position+4);
   ChunkData:=Position+8;
   if CRC32(@Data^[Position+4],TPasLLMSizeInt(ChunkLength)+4)<>GetU32(ChunkData+TPasLLMSizeInt(ChunkLength)) then begin
    RaiseError;
   end;

   case ChunkType of

    ChunkCgBI:begin
     // Apple's variant, which may precede the header
     CgBI:=true;
    end;

    ChunkIHDR:begin

     // Exactly one header with a valid combination of color type and bit depth
     if HeaderSeen or (ChunkLength<>13) then begin
      RaiseError;
     end;
     HeaderSeen:=true;
     if (GetU32(ChunkData)>(1 shl 24)) or (GetU32(ChunkData+4)>(1 shl 24)) then begin
      RaiseError;
     end;
     Width:=GetU32(ChunkData);
     Height:=GetU32(ChunkData+4);
     BitDepth:=Data^[ChunkData+8];
     ColorType:=Data^[ChunkData+9];
     Compression:=Data^[ChunkData+10];
     Filter:=Data^[ChunkData+11];
     Interlace:=Data^[ChunkData+12];
     if (((Width=0) or (Height=0)) or ((Compression<>0) or (Filter<>0))) or (Interlace>1) then begin
      RaiseError;
     end;
     case ColorType of
      0:begin
       Channels:=1;
       if not (BitDepth in [1,2,4,8,16]) then begin
        RaiseError;
       end;
      end;
      2:begin
       Channels:=3;
       if not (BitDepth in [8,16]) then begin
        RaiseError;
       end;
      end;
      3:begin
       Channels:=1;
       if not (BitDepth in [1,2,4,8]) then begin
        RaiseError;
       end;
      end;
      4:begin
       Channels:=2;
       if not (BitDepth in [8,16]) then begin
        RaiseError;
       end;
      end;
      6:begin
       Channels:=4;
       if not (BitDepth in [8,16]) then begin
        RaiseError;
       end;
      end;
      else begin
       RaiseError;
      end;
     end;

     // At most 1 GiB of samples, and the result has to be addressable
     if ColorType=3 then begin
      if (((1 shl 30) div Width) div 4)<Height then begin
       RaiseError;
      end;
     end else begin
      if (((1 shl 30) div Width) div Channels)<Height then begin
       RaiseError;
      end;
     end;
     if BitDepth=16 then begin
      OutputBytes:=8;
      aPixelFormat:=TPasLLMPNGPixelFormat.R16G16B16A16;
     end else begin
      OutputBytes:=4;
      aPixelFormat:=TPasLLMPNGPixelFormat.R8G8B8A8;
     end;
     if (TPasLLMInt64(Width)*Height)>(TPasLLMInt64(high(TPasLLMSizeInt)) div OutputBytes) then begin
      RaiseError;
     end;
     aImageWidth:=Width;
     aImageHeight:=Height;
     if aHeaderOnly then begin
      result:=true;
      exit;
     end;

    end;

    ChunkPLTE:begin

     // The palette comes after the header and before the image data; it is a suggestion for RGB images and
     // ignored there, gray images have none
     if ((not HeaderSeen) or DataSeen) or PaletteSeen then begin
      RaiseError;
     end;
     PaletteSeen:=true;
     if ColorType=3 then begin
      if (((ChunkLength mod 3)<>0) or (ChunkLength=0)) or (ChunkLength>(256*3)) then begin
       RaiseError;
      end;
      SetLength(Palette,ChunkLength div 3);
      for EntryIndex:=0 to length(Palette)-1 do begin
       Entry:=@Palette[EntryIndex];
       Entry^.Red:=Data^[ChunkData+(EntryIndex*3)];
       Entry^.Green:=Data^[(ChunkData+(EntryIndex*3))+1];
       Entry^.Blue:=Data^[(ChunkData+(EntryIndex*3))+2];
       Entry^.Alpha:=255;
      end;
     end;

    end;

    ChunktRNS:begin

     // Transparency comes after the header and the palette and before the image data
     if (not HeaderSeen) or DataSeen then begin
      RaiseError;
     end;
     case ColorType of
      0:begin
       // The gray sample that is transparent
       if ChunkLength<>2 then begin
        RaiseError;
       end;
       HasTransparentKey:=true;
       TransparentKey[0]:=GetU16(ChunkData);
      end;
      2:begin
       // The RGB sample that is transparent
       if ChunkLength<>6 then begin
        RaiseError;
       end;
       HasTransparentKey:=true;
       TransparentKey[0]:=GetU16(ChunkData);
       TransparentKey[1]:=GetU16(ChunkData+2);
       TransparentKey[2]:=GetU16(ChunkData+4);
      end;
      3:begin
       // Alpha for the first palette entries; entries beyond the palette are ignored
       if length(Palette)=0 then begin
        RaiseError;
       end;
       for EntryIndex:=0 to TPasLLMInt32(ChunkLength)-1 do begin
        if EntryIndex<length(Palette) then begin
         Palette[EntryIndex].Alpha:=Data^[ChunkData+EntryIndex];
        end;
       end;
      end;
      else begin
       // Images with an alpha channel have no tRNS chunk
       RaiseError;
      end;
     end;

    end;

    ChunkIDAT:begin

     // Collect the compressed image data, growing the buffer by doubling
     if (not HeaderSeen) or ((ColorType=3) and (length(Palette)=0)) then begin
      RaiseError;
     end;
     DataSeen:=true;
     if (CompressedCount+TPasLLMSizeInt(ChunkLength))>length(Compressed) then begin
      if ((length(Compressed)*2)+16)<(CompressedCount+TPasLLMSizeInt(ChunkLength)) then begin
       SetLength(Compressed,CompressedCount+TPasLLMSizeInt(ChunkLength));
      end else begin
       SetLength(Compressed,(length(Compressed)*2)+16);
      end;
     end;
     if ChunkLength>0 then begin
      Move(Data^[ChunkData],Compressed[CompressedCount],ChunkLength);
      inc(CompressedCount,ChunkLength);
     end;

    end;

    ChunkIEND:begin
     // The end of the stream, after the image data
     if (not HeaderSeen) or (CompressedCount=0) then begin
      RaiseError;
     end;
     Finished:=true;
     break;
    end;

    else begin
     // Other chunks are skipped
    end;

   end;

   Position:=(ChunkData+TPasLLMSizeInt(ChunkLength))+4;

  end;

  // Without the end chunk the stream still counts when header and image data are there; the decompression and the
  // size checks below decide whether the image data is complete
  if (not Finished) and ((not HeaderSeen) or (CompressedCount=0)) then begin
   RaiseError;
  end;

  // Decompress the image data, a zlib stream except in Apple's variant
  if not PasLLMInflate(@Compressed[0],CompressedCount,Decompressed,not CgBI) then begin
   RaiseError;
  end;
  Compressed:=nil;

  // Geometry of the samples; filters work on whole bytes, at least one
  BitsPerPixel:=Channels*BitDepth;
  FilterWidth:=BitsPerPixel shr 3;
  if FilterWidth<1 then begin
   FilterWidth:=1;
  end;
  case BitDepth of
   1:begin
    SampleScale:=$ffff;
   end;
   2:begin
    SampleScale:=$5555;
   end;
   4:begin
    SampleScale:=$1111;
   end;
   8:begin
    SampleScale:=$101;
   end;
   else begin
    SampleScale:=1;
   end;
  end;
  if Interlace=0 then begin
   StartPass:=0;
   EndPass:=0;
  end else begin
   StartPass:=1;
   EndPass:=7;
  end;

  // The decompressed data has to hold a filter byte and the samples of every row of every pass that is not empty
  Required:=0;
  MaximumLineLength:=0;
  for PassIndex:=StartPass to EndPass do begin
   if (Width>StartPoints[PassIndex,0]) and (Height>StartPoints[PassIndex,1]) then begin
    PassWidth:=((Width-StartPoints[PassIndex,0])+(Delta[PassIndex,0]-1)) div Delta[PassIndex,0];
    PassHeight:=((Height-StartPoints[PassIndex,1])+(Delta[PassIndex,1]-1)) div Delta[PassIndex,1];
    LineLength:=((TPasLLMSizeInt(PassWidth)*BitsPerPixel)+7) shr 3;
    inc(Required,(LineLength+1)*PassHeight);
    if MaximumLineLength<LineLength then begin
     MaximumLineLength:=LineLength;
    end;
   end;
  end;
  if length(Decompressed)<Required then begin
   RaiseError;
  end;

  // Unfilter row by row and expand the samples into the result
  SetLength(aImageData,(TPasLLMSizeInt(Width)*Height)*OutputBytes);
  SetLength(CurrentLine,MaximumLineLength);
  SetLength(PreviousLine,MaximumLineLength);
  DecompressPosition:=0;
  for PassIndex:=StartPass to EndPass do begin

   // Passes without columns or rows have no data at all
   if (Width<=StartPoints[PassIndex,0]) or (Height<=StartPoints[PassIndex,1]) then begin
    continue;
   end;
   StartX:=StartPoints[PassIndex,0];
   StartY:=StartPoints[PassIndex,1];
   DeltaX:=Delta[PassIndex,0];
   DeltaY:=Delta[PassIndex,1];
   PassWidth:=((Width-StartX)+(DeltaX-1)) div DeltaX;
   PassHeight:=((Height-StartY)+(DeltaY-1)) div DeltaY;
   LineLength:=((TPasLLMSizeInt(PassWidth)*BitsPerPixel)+7) shr 3;

   // The row above the first row of a pass is zero
   FillChar(PreviousLine[0],MaximumLineLength,#0);
   for RowIndex:=0 to PassHeight-1 do begin
    LineFilter:=Decompressed[DecompressPosition];
    Move(Decompressed[DecompressPosition+1],CurrentLine[0],LineLength);
    inc(DecompressPosition,LineLength+1);
    Unfilter(LineFilter,@CurrentLine[0],@PreviousLine[0],LineLength);
    HandleScanLine(@CurrentLine[0],StartY+(RowIndex*DeltaY));
    SwitchLine:=CurrentLine;
    CurrentLine:=PreviousLine;
    PreviousLine:=SwitchLine;
   end;

  end;

  if CgBI then begin
   CgBISwapBGRToRGBAndUnpremultiply;
  end;

  result:=true;

 except
  on EPasLLMPNG do begin
   result:=false;
  end;
 end;

 if not result then begin
  aImageData:=nil;
  aImageWidth:=0;
  aImageHeight:=0;
  aPixelFormat:=TPasLLMPNGPixelFormat.Unknown;
 end;

end;
{$endif}

function PasLLMSavePNGImage(const aImageData:TPasLLMPointer;const aImageWidth,aImageHeight:TPasLLMInt32;out aDestData:TPasLLMUInt8DynamicArray;const aImagePixelFormat:TPasLLMPNGPixelFormat;const aFast:boolean):boolean;
// The largest IDAT chunk written, the format allows up to 2^31-1 bytes
const MaximumChunkLength=TPasLLMSizeInt(1) shl 30;
var OutputCount:TPasLLMSizeInt;

 // Makes room for aCount more bytes of output, doubling the buffer when it runs short
 procedure EnsureOutput(const aCount:TPasLLMSizeInt);
 var Capacity:TPasLLMSizeInt;
 begin
  if (OutputCount+aCount)>length(aDestData) then begin
   Capacity:=(length(aDestData)*2)+16;
   if Capacity<(OutputCount+aCount) then begin
    Capacity:=OutputCount+aCount;
   end;
   SetLength(aDestData,Capacity);
  end;
 end;

 // Appends a big-endian 32 bit value
 procedure OutputU32(const aValue:TPasLLMUInt32);
 begin
  EnsureOutput(4);
  aDestData[OutputCount]:=(aValue shr 24) and $ff;
  aDestData[OutputCount+1]:=(aValue shr 16) and $ff;
  aDestData[OutputCount+2]:=(aValue shr 8) and $ff;
  aDestData[OutputCount+3]:=aValue and $ff;
  inc(OutputCount,4);
 end;

 // Appends a chunk: length, type, data and the CRC over type and data
 procedure OutputChunk(const aType:TPasLLMUInt32;const aData:TPasLLMPointer;const aLength:TPasLLMSizeInt);
 var TypeStart:TPasLLMSizeInt;
 begin
  OutputU32(aLength);
  TypeStart:=OutputCount;
  OutputU32(aType);
  if aLength>0 then begin
   EnsureOutput(aLength);
   Move(aData^,aDestData[OutputCount],aLength);
   inc(OutputCount,aLength);
  end;
  OutputU32(CRC32(@aDestData[TypeStart],aLength+4));
 end;

 // Filters a row with the given filter type into aOutput, aPrevious is the row above or zeros
 procedure ProcessLineFilter(const aInput,aPrevious,aOutput:PPasLLMUInt8Array;const aRowSize,aByteWidth:TPasLLMSizeInt;const aLineFilterIndex:TPasLLMInt32);
 var Index:TPasLLMSizeInt;
 begin
  case aLineFilterIndex of
   1:begin
    // Sub
    for Index:=0 to aRowSize-1 do begin
     if Index<aByteWidth then begin
      aOutput^[Index]:=aInput^[Index];
     end else begin
      aOutput^[Index]:=(aInput^[Index]-aInput^[Index-aByteWidth]) and $ff;
     end;
    end;
   end;
   2:begin
    // Up
    for Index:=0 to aRowSize-1 do begin
     aOutput^[Index]:=(aInput^[Index]-aPrevious^[Index]) and $ff;
    end;
   end;
   3:begin
    // Average
    for Index:=0 to aRowSize-1 do begin
     if Index<aByteWidth then begin
      aOutput^[Index]:=(aInput^[Index]-(aPrevious^[Index] shr 1)) and $ff;
     end else begin
      aOutput^[Index]:=(aInput^[Index]-((TPasLLMInt32(aInput^[Index-aByteWidth])+aPrevious^[Index]) shr 1)) and $ff;
     end;
    end;
   end;
   4:begin
    // Paeth
    for Index:=0 to aRowSize-1 do begin
     if Index<aByteWidth then begin
      aOutput^[Index]:=(aInput^[Index]-aPrevious^[Index]) and $ff;
     end else begin
      aOutput^[Index]:=(aInput^[Index]-Paeth(aInput^[Index-aByteWidth],aPrevious^[Index],aPrevious^[Index-aByteWidth])) and $ff;
     end;
    end;
   end;
   else begin
    // None
    Move(aInput^[0],aOutput^[0],aRowSize);
   end;
  end;
 end;

 // The sum of the filtered bytes taken as signed values, a cheap estimate of how well a row compresses
 function SumOfAbsoluteResiduals(const aRow:PPasLLMUInt8Array;const aRowSize:TPasLLMSizeInt):TPasLLMUInt64;
 var Index:TPasLLMSizeInt;
 begin
  result:=0;
  for Index:=0 to aRowSize-1 do begin
   if aRow^[Index]<128 then begin
    inc(result,aRow^[Index]);
   end else begin
    inc(result,256-aRow^[Index]);
   end;
  end;
 end;

var ByteWidth,RowSize,LineIndex,Index,Piece,Position:TPasLLMSizeInt;
    LineFilterIndex,BestLineFilterIndex:TPasLLMInt32;
    FakeEntropy,BestFakeEntropy:TPasLLMUInt64;
    Source:PPasLLMUInt8Array;
    {$ifndef BIG_ENDIAN}
    Input16:PPasLLMUInt16Array;
    {$endif}
    BigEndianData,Filtered,ZeroLine,Candidate,IDATData:TPasLLMUInt8DynamicArray;
    Header:array[0..12] of TPasLLMUInt8;
    Value:TPasLLMUInt8;
begin

 result:=false;
 aDestData:=nil;
 case aImagePixelFormat of
  TPasLLMPNGPixelFormat.R8G8B8A8:begin
   ByteWidth:=4;
  end;
  TPasLLMPNGPixelFormat.R16G16B16A16:begin
   ByteWidth:=8;
  end;
  else begin
   exit;
  end;
 end;
 if (((not assigned(aImageData)) or (aImageWidth<=0)) or (aImageHeight<=0)) or
    ((((TPasLLMInt64(aImageWidth)*ByteWidth)+1)*aImageHeight)>(high(TPasLLMSizeInt) div 2)) then begin
  exit;
 end;
 RowSize:=TPasLLMSizeInt(aImageWidth)*ByteWidth;

 // PNG stores sixteen bit samples most significant byte first
 Source:=aImageData;
 {$ifndef BIG_ENDIAN}
 if ByteWidth=8 then begin
  SetLength(BigEndianData,RowSize*aImageHeight);
  Input16:=aImageData;
  for Index:=0 to ((RowSize*aImageHeight) shr 1)-1 do begin
   BigEndianData[Index shl 1]:=Input16^[Index] shr 8;
   BigEndianData[(Index shl 1)+1]:=Input16^[Index] and $ff;
  end;
  Source:=@BigEndianData[0];
 end;
 {$endif}

 // Filter every row, with the filter of the smallest signed residuals unless aFast asks for none
 SetLength(Filtered,(RowSize+1)*aImageHeight);
 SetLength(ZeroLine,RowSize);
 SetLength(Candidate,RowSize);
 for LineIndex:=0 to aImageHeight-1 do begin
  BestLineFilterIndex:=0;
  if not aFast then begin
   BestFakeEntropy:=high(TPasLLMUInt64);
   for LineFilterIndex:=0 to 4 do begin
    if LineIndex=0 then begin
     ProcessLineFilter(@Source^[0],@ZeroLine[0],@Candidate[0],RowSize,ByteWidth,LineFilterIndex);
    end else begin
     ProcessLineFilter(@Source^[LineIndex*RowSize],@Source^[(LineIndex-1)*RowSize],@Candidate[0],RowSize,ByteWidth,LineFilterIndex);
    end;
    FakeEntropy:=SumOfAbsoluteResiduals(@Candidate[0],RowSize);
    if BestFakeEntropy>FakeEntropy then begin
     BestFakeEntropy:=FakeEntropy;
     BestLineFilterIndex:=LineFilterIndex;
    end;
   end;
  end;
  Filtered[LineIndex*(RowSize+1)]:=BestLineFilterIndex;
  if LineIndex=0 then begin
   ProcessLineFilter(@Source^[0],@ZeroLine[0],@Filtered[1],RowSize,ByteWidth,BestLineFilterIndex);
  end else begin
   ProcessLineFilter(@Source^[LineIndex*RowSize],@Source^[(LineIndex-1)*RowSize],@Filtered[(LineIndex*(RowSize+1))+1],RowSize,ByteWidth,BestLineFilterIndex);
  end;
 end;
 BigEndianData:=nil;
 Candidate:=nil;
 ZeroLine:=nil;

 // Compress the filtered rows as one zlib stream
 if aFast then begin
  if not PasLLMDeflate(@Filtered[0],length(Filtered),IDATData,TPasLLMDeflateMode.VeryFast,true) then begin
   exit;
  end;
 end else begin
  if not PasLLMDeflate(@Filtered[0],length(Filtered),IDATData,TPasLLMDeflateMode.Medium,true) then begin
   exit;
  end;
 end;
 Filtered:=nil;

 // Signature and header: size, bit depth, color type RGBA, deflate, adaptive filters, no interlace
 OutputCount:=0;
 SetLength(aDestData,length(IDATData)+128);
 EnsureOutput(8);
 Move(PNGSignature[0],aDestData[0],8);
 OutputCount:=8;
 Header[0]:=(TPasLLMUInt32(aImageWidth) shr 24) and $ff;
 Header[1]:=(TPasLLMUInt32(aImageWidth) shr 16) and $ff;
 Header[2]:=(TPasLLMUInt32(aImageWidth) shr 8) and $ff;
 Header[3]:=TPasLLMUInt32(aImageWidth) and $ff;
 Header[4]:=(TPasLLMUInt32(aImageHeight) shr 24) and $ff;
 Header[5]:=(TPasLLMUInt32(aImageHeight) shr 16) and $ff;
 Header[6]:=(TPasLLMUInt32(aImageHeight) shr 8) and $ff;
 Header[7]:=TPasLLMUInt32(aImageHeight) and $ff;
 if ByteWidth=8 then begin
  Header[8]:=16;
 end else begin
  Header[8]:=8;
 end;
 Header[9]:=6;
 Header[10]:=0;
 Header[11]:=0;
 Header[12]:=0;
 OutputChunk(TPasLLMUInt32($49484452),@Header[0],13);

 // sRGB with perceptual intent and the matching gamma of 1/2.2
 Value:=0;
 OutputChunk(TPasLLMUInt32($73524742),@Value,1);
 Header[0]:=$00;
 Header[1]:=$00;
 Header[2]:=$b1;
 Header[3]:=$8f;
 OutputChunk(TPasLLMUInt32($67414d41),@Header[0],4);

 // Image data, split into chunks of at most 1 GiB, and the end
 Position:=0;
 repeat
  Piece:=length(IDATData)-Position;
  if Piece>MaximumChunkLength then begin
   Piece:=MaximumChunkLength;
  end;
  OutputChunk(TPasLLMUInt32($49444154),@IDATData[Position],Piece);
  inc(Position,Piece);
 until Position>=length(IDATData);
 OutputChunk(TPasLLMUInt32($49454e44),nil,0);

 SetLength(aDestData,OutputCount);
 result:=true;

end;

end.
