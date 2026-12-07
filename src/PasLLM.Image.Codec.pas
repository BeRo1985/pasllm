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
unit PasLLM.Image.Codec;
{$i PasLLM.inc}

interface

uses SysUtils,
     Classes,
     PasLLM.Types,
     PasLLM.Image;

// Image file formats the codecs read and write.
type TPasLLMImageFileFormat=
      (
       Unknown,
       PNG,
       JPEG,
       BMP,
       QOI,
       PNM,
       PAM
      );
     PPasLLMImageFileFormat=^TPasLLMImageFileFormat;

// Default JPEG quality of the encoder, 1 to 100.
const PasLLMImageDefaultJPEGQuality=95;

// Detects the format from the first bytes of an image stream.
function PasLLMImageFileFormatFromData(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt):TPasLLMImageFileFormat;

// Picks the format from the extension of a file name.
function PasLLMImageFileFormatFromFileName(const aFileName:string):TPasLLMImageFileFormat;

// Picks the format for writing: only extensions whose content the encoders write. The PNM encoder writes colour PPM,
// so .pgm and .pbm give unknown.
function PasLLMImageOutputFileFormatFromFileName(const aFileName:string):TPasLLMImageFileFormat;

// Decodes a PNG, JPEG, BMP, QOI, PBM/PGM/PPM or PAM stream, detected by its content. Sixteen-bit PNG, PGM, PPM and PAM
// images also fill RGBA16. Raises EPasLLMImage for data in no supported format.
function PasLLMDecodeImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt):TPasLLMImagePixels;

// Reads and decodes an image file; the format follows the content, not the extension.
function PasLLMLoadImageFile(const aFileName:string):TPasLLMImagePixels;

// Encodes pixels in the given format. aQuality applies to JPEG. aSixteenBits writes a 16-bit PNG from RGBA16, or from
// widened RGBA when RGBA16 is empty, and is only valid for PNG. JPEG and PPM drop the alpha channel.
function PasLLMEncodeImage(const aPixels:TPasLLMImagePixels;const aFormat:TPasLLMImageFileFormat;
                           const aQuality:TPasLLMInt32=PasLLMImageDefaultJPEGQuality;
                           const aSixteenBits:boolean=false):TPasLLMUInt8DynamicArray;

// Encodes pixels in the format given by the extension of the file name and writes the file.
procedure PasLLMSaveImageFile(const aFileName:string;const aPixels:TPasLLMImagePixels;
                              const aQuality:TPasLLMInt32=PasLLMImageDefaultJPEGQuality;
                              const aSixteenBits:boolean=false);

implementation

uses PasLLM.Image.BMP,
     PasLLM.Image.JPEG,
     PasLLM.Image.PNG,
     PasLLM.Image.QOI;

// Names of the formats for messages.
const ImageFileFormatNames:array[TPasLLMImageFileFormat] of string=
       (
        'unknown',
        'PNG',
        'JPEG',
        'BMP',
        'QOI',
        'PNM',
        'PAM'
       );

// Reading position in the header and the samples of a PNM or PAM stream.
type TPasLLMImagePNMReader=record
      Bytes:PPasLLMUInt8Array;
      Size:TPasLLMSizeInt;
      Position:TPasLLMSizeInt;
     end;
     PPasLLMImagePNMReader=^TPasLLMImagePNMReader;

     // The channel samples of one pixel
     TPasLLMImagePNMSamples=array[0..3] of TPasLLMUInt32;

function PasLLMImageFileFormatFromData(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt):TPasLLMImageFileFormat;
var Bytes:PPasLLMUInt8Array;
begin

 result:=TPasLLMImageFileFormat.Unknown;
 if (not assigned(aData)) or (aDataSize<3) then begin
  exit;
 end;
 Bytes:=aData;

 // Signatures of the binary formats; the portable formats are P1 to P6 followed by white space and P7 followed by a
 // line break
 if (aDataSize>=8) and
    (Bytes^[0]=$89) and (Bytes^[1]=$50) and (Bytes^[2]=$4e) and (Bytes^[3]=$47) and
    (Bytes^[4]=$0d) and (Bytes^[5]=$0a) and (Bytes^[6]=$1a) and (Bytes^[7]=$0a) then begin
  result:=TPasLLMImageFileFormat.PNG;
 end else if (Bytes^[0]=$ff) and (Bytes^[1]=$d8) and (Bytes^[2]=$ff) then begin
  result:=TPasLLMImageFileFormat.JPEG;
 end else if (Bytes^[0]=ord('B')) and (Bytes^[1]=ord('M')) then begin
  result:=TPasLLMImageFileFormat.BMP;
 end else if (aDataSize>=4) and
             (Bytes^[0]=ord('q')) and (Bytes^[1]=ord('o')) and (Bytes^[2]=ord('i')) and (Bytes^[3]=ord('f')) then begin
  result:=TPasLLMImageFileFormat.QOI;
 end else if Bytes^[0]=ord('P') then begin
  if (Bytes^[1]>=ord('1')) and (Bytes^[1]<=ord('6')) and (Bytes^[2] in [9,10,13,32]) then begin
   result:=TPasLLMImageFileFormat.PNM;
  end else if (Bytes^[1]=ord('7')) and (Bytes^[2] in [10,13]) then begin
   result:=TPasLLMImageFileFormat.PAM;
  end;
 end;

end;

function PasLLMImageFileFormatFromFileName(const aFileName:string):TPasLLMImageFileFormat;
var Extension:string;
begin
 Extension:=LowerCase(ExtractFileExt(aFileName));
 if Extension='.png' then begin
  result:=TPasLLMImageFileFormat.PNG;
 end else if (Extension='.jpg') or (Extension='.jpeg') or (Extension='.jpe') or (Extension='.jfif') then begin
  result:=TPasLLMImageFileFormat.JPEG;
 end else if (Extension='.bmp') or (Extension='.dib') then begin
  result:=TPasLLMImageFileFormat.BMP;
 end else if Extension='.qoi' then begin
  result:=TPasLLMImageFileFormat.QOI;
 end else if (Extension='.ppm') or (Extension='.pgm') or (Extension='.pbm') or (Extension='.pnm') then begin
  result:=TPasLLMImageFileFormat.PNM;
 end else if Extension='.pam' then begin
  result:=TPasLLMImageFileFormat.PAM;
 end else begin
  result:=TPasLLMImageFileFormat.Unknown;
 end;
end;

function PasLLMImageOutputFileFormatFromFileName(const aFileName:string):TPasLLMImageFileFormat;
var Extension:string;
begin
 Extension:=LowerCase(ExtractFileExt(aFileName));
 if (Extension='.pgm') or (Extension='.pbm') then begin
  result:=TPasLLMImageFileFormat.Unknown;
 end else begin
  result:=PasLLMImageFileFormatFromFileName(aFileName);
 end;
end;

// Raises the error for an invalid PNM or PAM stream.
procedure PNMError;
begin
 raise EPasLLMImage.Create('Invalid PNM or PAM image data');
end;

// Skips white space and comments that run from # to the end of the line.
procedure PNMSkipSpace(var aReader:TPasLLMImagePNMReader);
begin
 while aReader.Position<aReader.Size do begin
  if aReader.Bytes^[aReader.Position]=ord('#') then begin
   while (aReader.Position<aReader.Size) and (not (aReader.Bytes^[aReader.Position] in [10,13])) do begin
    inc(aReader.Position);
   end;
  end else if aReader.Bytes^[aReader.Position] in [9,10,11,12,13,32] then begin
   inc(aReader.Position);
  end else begin
   break;
  end;
 end;
end;

// Reads the next white-space-separated token of a header.
function PNMReadToken(var aReader:TPasLLMImagePNMReader):TPasLLMRawByteString;
var Start:TPasLLMSizeInt;
begin
 PNMSkipSpace(aReader);
 Start:=aReader.Position;
 while (aReader.Position<aReader.Size) and (not (aReader.Bytes^[aReader.Position] in [9,10,11,12,13,32,ord('#')])) do begin
  inc(aReader.Position);
 end;
 if (aReader.Position=Start) or ((aReader.Position-Start)>32) then begin
  PNMError;
 end;
 result:='';
 SetLength(result,aReader.Position-Start);
 Move(aReader.Bytes^[Start],result[1],aReader.Position-Start);
end;

// Reads a decimal number of a header or of a plain-text raster.
function PNMReadNumber(var aReader:TPasLLMImagePNMReader):TPasLLMInt64;
var Token:TPasLLMRawByteString;
    Index:TPasLLMInt32;
begin
 Token:=PNMReadToken(aReader);
 result:=0;
 for Index:=1 to length(Token) do begin
  if (Token[Index]<'0') or (Token[Index]>'9') or (result>TPasLLMInt64(high(TPasLLMInt32))) then begin
   PNMError;
  end;
  result:=(result*10)+(ord(Token[Index])-ord('0'));
 end;
end;

// Reads one sample of the raster: a digit of a plain bitmap, a decimal number of plain gray or color, a byte or a
// big-endian 16-bit value of the binary formats.
function PNMReadSample(var aReader:TPasLLMImagePNMReader;const aPlain,aWide,aBitmap:boolean):TPasLLMUInt32;
begin
 if aPlain then begin
  if aBitmap then begin
   PNMSkipSpace(aReader);
   if (aReader.Position>=aReader.Size) or (not (aReader.Bytes^[aReader.Position] in [ord('0'),ord('1')])) then begin
    PNMError;
   end;
   result:=aReader.Bytes^[aReader.Position]-ord('0');
   inc(aReader.Position);
  end else begin
   result:=PNMReadNumber(aReader);
  end;
 end else if aWide then begin
  if (aReader.Position+2)>aReader.Size then begin
   PNMError;
  end;
  result:=(TPasLLMUInt32(aReader.Bytes^[aReader.Position]) shl 8) or aReader.Bytes^[aReader.Position+1];
  inc(aReader.Position,2);
 end else begin
  if aReader.Position>=aReader.Size then begin
   PNMError;
  end;
  result:=aReader.Bytes^[aReader.Position];
  inc(aReader.Position);
 end;
end;

// Decodes P1 to P6 and P7 into RGBA8, and into RGBA16 as well when the samples are wider than eight bits.
function DecodePNM(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt):TPasLLMImagePixels;
var Reader:TPasLLMImagePNMReader;
    Magic,Key,TupleType:TPasLLMRawByteString;
    Width,Height,Depth,MaximumValue:TPasLLMInt64;
    Kind,Channel,ChannelCount,RowIndex,ColumnIndex,BitIndex:TPasLLMInt32;
    Plain,Wide,Bitmap,HasAlpha,Gray:boolean;
    Samples:TPasLLMImagePNMSamples;
    Value:TPasLLMUInt32;
    PixelOffset,RowStart,RasterSize:TPasLLMSizeInt;
begin

 result:=Default(TPasLLMImagePixels);
 Reader.Bytes:=aData;
 Reader.Size:=aDataSize;
 Reader.Position:=0;
 Magic:=PNMReadToken(Reader);
 if (length(Magic)<>2) or (Magic[1]<>'P') or (Magic[2]<'1') or (Magic[2]>'7') then begin
  PNMError;
 end;
 Kind:=ord(Magic[2])-ord('0');

 // P7 names its fields; P1 to P6 list width, height and, except for bitmaps, the largest sample value
 TupleType:='';
 if Kind=7 then begin
  Width:=-1;
  Height:=-1;
  Depth:=-1;
  MaximumValue:=-1;
  repeat
   Key:=PNMReadToken(Reader);
   if Key='WIDTH' then begin
    Width:=PNMReadNumber(Reader);
   end else if Key='HEIGHT' then begin
    Height:=PNMReadNumber(Reader);
   end else if Key='DEPTH' then begin
    Depth:=PNMReadNumber(Reader);
   end else if Key='MAXVAL' then begin
    MaximumValue:=PNMReadNumber(Reader);
   end else if Key='TUPLTYPE' then begin
    TupleType:=PNMReadToken(Reader);
   end else if Key<>'ENDHDR' then begin
    PNMError;
   end;
  until Key='ENDHDR';
  if (Depth<1) or (Depth>4) then begin
   PNMError;
  end;
  ChannelCount:=Depth;
  Bitmap:=false;
 end else begin
  Width:=PNMReadNumber(Reader);
  Height:=PNMReadNumber(Reader);
  Bitmap:=(Kind=1) or (Kind=4);
  if Bitmap then begin
   MaximumValue:=1;
  end else begin
   MaximumValue:=PNMReadNumber(Reader);
  end;
  if (Kind=3) or (Kind=6) then begin
   ChannelCount:=3;
  end else begin
   ChannelCount:=1;
  end;
 end;
 if (Width<=0) or (Height<=0) or (MaximumValue<1) or (MaximumValue>65535) or
    ((Width*Height)>((high(TPasLLMSizeInt) div 8) div ChannelCount)) then begin
  PNMError;
 end;

 // One white space character separates the header from a binary raster; a CR LF pair counts as one when the rest
 // of the data is exactly the raster
 Plain:=(Kind>=1) and (Kind<=3);
 Wide:=MaximumValue>255;
 if not Plain then begin
  if (Reader.Position>=Reader.Size) or (not (Reader.Bytes^[Reader.Position] in [9,10,11,12,13,32])) then begin
   PNMError;
  end;
  if Bitmap then begin
   RasterSize:=((Width+7) shr 3)*Height;
  end else if Wide then begin
   RasterSize:=((Width*Height)*ChannelCount)*2;
  end else begin
   RasterSize:=(Width*Height)*ChannelCount;
  end;
  if (Reader.Bytes^[Reader.Position]=13) and ((Reader.Position+1)<Reader.Size) and (Reader.Bytes^[Reader.Position+1]=10) and
     ((Reader.Size-(Reader.Position+2))=RasterSize) then begin
   inc(Reader.Position);
  end;
  inc(Reader.Position);
 end;

 // Channel meaning: gray or color, each optionally with alpha as the last channel
 Gray:=ChannelCount<=2;
 HasAlpha:=(ChannelCount=2) or (ChannelCount=4);
 if (Kind=7) and ((TupleType='RGB') or (TupleType='GRAYSCALE') or (TupleType='BLACKANDWHITE')) then begin
  HasAlpha:=false;
 end;

 result.Width:=Width;
 result.Height:=Height;
 SetLength(result.RGBA,PasLLMImageValueCount(result.Width,result.Height,4,1));
 if Wide then begin
  SetLength(result.RGBA16,length(result.RGBA));
 end;

 // Samples row by row; binary bitmaps pack eight pixels per byte with each row starting on a new byte, and a set
 // bit means black in both bitmap forms
 FillChar(Samples,SizeOf(TPasLLMImagePNMSamples),#0);
 PixelOffset:=0;
 for RowIndex:=0 to result.Height-1 do begin
  RowStart:=Reader.Position;
  for ColumnIndex:=0 to result.Width-1 do begin

   if Bitmap and not Plain then begin
    if (RowStart+(ColumnIndex shr 3))>=Reader.Size then begin
     PNMError;
    end;
    BitIndex:=7-(ColumnIndex and 7);
    Samples[0]:=(Reader.Bytes^[RowStart+(ColumnIndex shr 3)] shr BitIndex) and 1;
   end else begin
    for Channel:=0 to ChannelCount-1 do begin
     Samples[Channel]:=PNMReadSample(Reader,Plain,Wide,Bitmap);
     if Samples[Channel]>MaximumValue then begin
      Samples[Channel]:=MaximumValue;
     end;
    end;
   end;
   if Bitmap then begin
    Samples[0]:=1-Samples[0];
   end;

   for Channel:=0 to 3 do begin
    if Channel=3 then begin
     if HasAlpha then begin
      Value:=Samples[ChannelCount-1];
     end else begin
      Value:=MaximumValue;
     end;
    end else if Gray then begin
     Value:=Samples[0];
    end else begin
     Value:=Samples[Channel];
    end;
    result.RGBA[PixelOffset+Channel]:=TPasLLMUInt8(((TPasLLMUInt64(Value)*255)+(TPasLLMUInt64(MaximumValue) shr 1)) div TPasLLMUInt64(MaximumValue));
    if Wide then begin
     result.RGBA16[PixelOffset+Channel]:=TPasLLMUInt16(((TPasLLMUInt64(Value)*65535)+(TPasLLMUInt64(MaximumValue) shr 1)) div TPasLLMUInt64(MaximumValue));
    end;
   end;
   inc(PixelOffset,4);

  end;
  if Bitmap and not Plain then begin
   Reader.Position:=RowStart+((result.Width+7) shr 3);
  end;
 end;

end;

function PasLLMDecodeImage(const aData:TPasLLMPointer;const aDataSize:TPasLLMSizeInt):TPasLLMImagePixels;
var Format:TPasLLMImageFileFormat;
    Decoded:boolean;
    Data:TPasLLMUInt8DynamicArray;
    Width,Height:TPasLLMInt32;
    PixelFormat:TPasLLMPNGPixelFormat;
    SRGB:boolean;
    Wide:PPasLLMUInt16Array;
    Index:TPasLLMSizeInt;
begin

 result:=Default(TPasLLMImagePixels);
 Format:=PasLLMImageFileFormatFromData(aData,aDataSize);
 Decoded:=false;
 Width:=0;
 Height:=0;
 case Format of
  TPasLLMImageFileFormat.PNG:begin
   Decoded:=PasLLMLoadPNGImage(aData,aDataSize,Data,Width,Height,false,PixelFormat);
   if Decoded and (PixelFormat=TPasLLMPNGPixelFormat.R16G16B16A16) then begin

    // Sixteen-bit pixels keep their values in RGBA16, and RGBA takes the upper byte of each
    result.Width:=Width;
    result.Height:=Height;
    SetLength(result.RGBA,PasLLMImageValueCount(Width,Height,4,1));
    SetLength(result.RGBA16,length(result.RGBA));
    if length(Data)<>(length(result.RGBA)*SizeOf(TPasLLMUInt16)) then begin
     raise EPasLLMImage.Create('Invalid PNG decoder output');
    end;
    Wide:=@Data[0];
    for Index:=0 to length(result.RGBA)-1 do begin
     result.RGBA16[Index]:=Wide^[Index];
     result.RGBA[Index]:=TPasLLMUInt8(Wide^[Index] shr 8);
    end;
    exit;

   end;
  end;
  TPasLLMImageFileFormat.JPEG:begin
   Decoded:=PasLLMLoadJPEGImage(aData,aDataSize,Data,Width,Height,false);
  end;
  TPasLLMImageFileFormat.BMP:begin
   Decoded:=PasLLMLoadBMPImage(aData,aDataSize,Data,Width,Height,false);
  end;
  TPasLLMImageFileFormat.QOI:begin
   Decoded:=PasLLMLoadQOIImage(aData,aDataSize,Data,Width,Height,false,SRGB);
  end;
  TPasLLMImageFileFormat.PNM,TPasLLMImageFileFormat.PAM:begin
   result:=DecodePNM(aData,aDataSize);
   exit;
  end;
  else begin
   raise EPasLLMImage.Create('Unknown image format');
  end;
 end;
 if not Decoded then begin
  raise EPasLLMImage.Create('Invalid or unsupported '+ImageFileFormatNames[Format]+' image data');
 end;

 result.Width:=Width;
 result.Height:=Height;
 result.RGBA:=Data;
 result.Validate;

end;

function PasLLMLoadImageFile(const aFileName:string):TPasLLMImagePixels;
var Stream:TFileStream;
    Data:TPasLLMUInt8DynamicArray;
begin

 // The whole file goes into memory; the codecs work on complete streams
 Stream:=TFileStream.Create(aFileName,fmOpenRead or fmShareDenyWrite);
 try
  if Stream.Size>high(TPasLLMInt32) then begin
   raise EPasLLMImage.Create('Image file is too large: '+aFileName);
  end;
  Data:=nil;
  SetLength(Data,Stream.Size);
  if length(Data)>0 then begin
   Stream.ReadBuffer(Data[0],length(Data));
  end;
 finally
  FreeAndNil(Stream);
 end;

 // Decoder errors name the file
 try
  if length(Data)>0 then begin
   result:=PasLLMDecodeImage(@Data[0],length(Data));
  end else begin
   result:=PasLLMDecodeImage(nil,0);
  end;
 except
  on E:EPasLLMImage do begin
   raise EPasLLMImage.Create(E.Message+': '+aFileName);
  end;
 end;

end;

// Encodes RGBA8 as binary PAM with an alpha channel.
function EncodePAM(const aPixels:TPasLLMImagePixels):TPasLLMUInt8DynamicArray;
var Header:TPasLLMRawByteString;
begin
 Header:='P7'#10'WIDTH '+TPasLLMRawByteString(IntToStr(aPixels.Width))+#10'HEIGHT '+TPasLLMRawByteString(IntToStr(aPixels.Height))+
         #10'DEPTH 4'#10'MAXVAL 255'#10'TUPLTYPE RGB_ALPHA'#10'ENDHDR'#10;
 result:=nil;
 SetLength(result,length(Header)+length(aPixels.RGBA));
 Move(Header[1],result[0],length(Header));
 Move(aPixels.RGBA[0],result[length(Header)],length(aPixels.RGBA));
end;

// Encodes RGB8 as binary PPM without the alpha channel.
function EncodePPM(const aPixels:TPasLLMImagePixels):TPasLLMUInt8DynamicArray;
var Header:TPasLLMRawByteString;
    PixelIndex,Offset:TPasLLMSizeInt;
begin
 Header:='P6'#10+TPasLLMRawByteString(IntToStr(aPixels.Width))+' '+TPasLLMRawByteString(IntToStr(aPixels.Height))+#10'255'#10;
 result:=nil;
 SetLength(result,length(Header)+((length(aPixels.RGBA) div 4)*3));
 Move(Header[1],result[0],length(Header));
 Offset:=length(Header);
 for PixelIndex:=0 to (length(aPixels.RGBA) div 4)-1 do begin
  Move(aPixels.RGBA[PixelIndex*4],result[Offset],3);
  inc(Offset,3);
 end;
end;

function PasLLMEncodeImage(const aPixels:TPasLLMImagePixels;const aFormat:TPasLLMImageFileFormat;const aQuality:TPasLLMInt32;
                           const aSixteenBits:boolean):TPasLLMUInt8DynamicArray;
var Encoded:boolean;
    Wide:TPasLLMUInt16DynamicArray;
    Index:TPasLLMSizeInt;
begin

 aPixels.Validate;
 if aSixteenBits and (aFormat<>TPasLLMImageFileFormat.PNG) then begin
  raise EPasLLMImage.Create('Sixteen bits per channel require PNG');
 end;
 result:=nil;
 Encoded:=false;
 case aFormat of
  TPasLLMImageFileFormat.PNG:begin
   if aSixteenBits then begin

    // Sixteen-bit output takes RGBA16, or widens the eight-bit values exactly when there is none
    if length(aPixels.RGBA16)>0 then begin
     Wide:=aPixels.RGBA16;
    end else begin
     Wide:=nil;
     SetLength(Wide,length(aPixels.RGBA));
     for Index:=0 to length(Wide)-1 do begin
      Wide[Index]:=TPasLLMUInt16(aPixels.RGBA[Index]*257);
     end;
    end;
    Encoded:=PasLLMSavePNGImage(@Wide[0],aPixels.Width,aPixels.Height,result,TPasLLMPNGPixelFormat.R16G16B16A16);

   end else begin
    Encoded:=PasLLMSavePNGImage(@aPixels.RGBA[0],aPixels.Width,aPixels.Height,result,TPasLLMPNGPixelFormat.R8G8B8A8);
   end;
  end;
  TPasLLMImageFileFormat.JPEG:begin
   if (aQuality<1) or (aQuality>100) then begin
    raise EPasLLMImage.Create('JPEG quality must be between 1 and 100');
   end;
   Encoded:=PasLLMSaveJPEGImage(@aPixels.RGBA[0],aPixels.Width,aPixels.Height,result,aQuality);
  end;
  TPasLLMImageFileFormat.BMP:begin
   Encoded:=PasLLMSaveBMPImage(@aPixels.RGBA[0],aPixels.Width,aPixels.Height,result);
  end;
  TPasLLMImageFileFormat.QOI:begin
   Encoded:=PasLLMSaveQOIImage(@aPixels.RGBA[0],aPixels.Width,aPixels.Height,result);
  end;
  TPasLLMImageFileFormat.PNM:begin
   result:=EncodePPM(aPixels);
   Encoded:=true;
  end;
  TPasLLMImageFileFormat.PAM:begin
   result:=EncodePAM(aPixels);
   Encoded:=true;
  end;
  else begin
   raise EPasLLMImage.Create('Unknown image output format');
  end;
 end;
 if not Encoded then begin
  raise EPasLLMImage.Create('Unable to encode the image as '+ImageFileFormatNames[aFormat]);
 end;

end;

procedure PasLLMSaveImageFile(const aFileName:string;const aPixels:TPasLLMImagePixels;const aQuality:TPasLLMInt32;
                              const aSixteenBits:boolean);
var Format:TPasLLMImageFileFormat;
    Data:TPasLLMUInt8DynamicArray;
    Stream:TFileStream;
begin

 Format:=PasLLMImageOutputFileFormatFromFileName(aFileName);
 if Format=TPasLLMImageFileFormat.Unknown then begin
  raise EPasLLMImage.Create('Unsupported image output extension: '+aFileName);
 end;
 Data:=PasLLMEncodeImage(aPixels,Format,aQuality,aSixteenBits);

 Stream:=TFileStream.Create(aFileName,fmCreate);
 try
  Stream.WriteBuffer(Data[0],length(Data));
 finally
  FreeAndNil(Stream);
 end;

end;

end.
