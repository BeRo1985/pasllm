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
unit PasLLM.Audio.Ogg;
{$i PasLLM.inc}

// Pages and packets of Ogg streams (RFC 3533). The writer cuts the packets of one logical stream into lacing values
// of up to 255 bytes and gathers them into pages, each with the capture pattern "OggS", its flags, the granule
// position of the last packet ending on it, the serial number, the sequence number and the CRC-32 (polynomial
// 04C11DB7, from zero, not reflected, over the page with its check sum field zero).
//
// The reader works on a stream in memory. A page counts only where its version is zero, it lies wholly within the
// data and its CRC is right; anything else is skipped byte by byte up to the next valid page, so that damage costs
// only the pages it hits. The first page with the beginning-of-stream flag whose first packet starts with the given
// signature selects the logical stream; pages of other, multiplexed streams are passed over. A packet is complete
// where a lacing value below 255 ends it; a packet whose first or last part is missing (a continued page without an
// open packet, a gap in the sequence numbers, a page that does not continue an open packet) is left out.

interface

uses SysUtils,
     PasLLM.Types;

// Flags of an Ogg page.
const PasLLMOggFlagContinued=$01;

      PasLLMOggFlagFirst=$02;

      PasLLMOggFlagLast=$04;

      // Size of the fixed part of a page header
      PasLLMOggPageHeaderSize=27;

type // The codec of an Ogg stream, from the signature of its first packet
     TPasLLMOggCodec=
      (
       Unknown,
       Opus,
       Vorbis,
       FLAC
      );
     PPasLLMOggCodec=^TPasLLMOggCodec;

     // A packet of the reader: where its bytes lie in the packet data, its size, the index of the page it completes
     // on and the index of the link of a chained stream it belongs to
     TPasLLMOggPacket=record
      Offset:TPasLLMSizeInt;
      Size:TPasLLMSizeInt;
      Page:TPasLLMInt32;
      Link:TPasLLMInt32;
     end;
     PPasLLMOggPacket=^TPasLLMOggPacket;

     TPasLLMOggPackets=array of TPasLLMOggPacket;

     // A page of the logical stream on which packets complete: its granule position, whether it ends the stream,
     // the first of its packets and their count
     TPasLLMOggPage=record
      Granule:TPasLLMInt64;
      EndOfStream:boolean;
      FirstPacket:TPasLLMInt32;
      CountPackets:TPasLLMInt32;
     end;
     PPasLLMOggPage=^TPasLLMOggPage;

     TPasLLMOggPages=array of TPasLLMOggPage;

     // A link of a chained stream: its serial number and its first packet
     TPasLLMOggLink=record
      Serial:TPasLLMUInt32;
      FirstPacket:TPasLLMInt32;
     end;
     PPasLLMOggLink=^TPasLLMOggLink;

     TPasLLMOggLinks=array of TPasLLMOggLink;

     { TPasLLMOggReader }

     // The packets of one logical stream, or of the links of a chained stream, put together across pages
     TPasLLMOggReader=class
      private
       fData:PPasLLMUInt8Array;
       fSize:TPasLLMSizeInt;
       fPacketData:TPasLLMUInt8DynamicArray;
       fPacketDataSize:TPasLLMSizeInt;
       fPackets:TPasLLMOggPackets;
       fCountPackets:TPasLLMInt32;
       fPages:TPasLLMOggPages;
       fCountPages:TPasLLMInt32;
       fLinks:TPasLLMOggLinks;
       fCountLinks:TPasLLMInt32;
       fFound:boolean;
       fEnded:boolean;
       function PageAt(const aPosition:TPasLLMSizeInt;out aPageSize:TPasLLMSizeInt):boolean;
       procedure AppendPacketData(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
       procedure AddPacket(const aOffset,aSize:TPasLLMSizeInt);
       procedure AddPage(const aGranule:TPasLLMInt64;const aEndOfStream:boolean;const aFirstPacket:TPasLLMInt32);
       procedure AddLink(const aSerial:TPasLLMUInt32);
       procedure Parse(const aSignature:TPasLLMRawByteString;const aFollowChain:boolean);
      public
       // Reads the stream of aSize bytes at aData, which stays owned by the caller while the constructor runs. The
       // logical stream is the first whose first packet starts with aSignature; with aFollowChain a following
       // logical stream with the same signature, after the end of the one before, continues as the next link
       constructor Create(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;const aSignature:TPasLLMRawByteString;
                          const aFollowChain:boolean=false); reintroduce;
       destructor Destroy; override;
       // The bytes of packet aIndex, nil for an empty packet or an index out of range
       function PacketData(const aIndex:TPasLLMInt32):TPasLLMPointer;
      public
       // Whether a logical stream with the signature was found, and whether its last link ended with its flag
       property Found:boolean read fFound;
       property Ended:boolean read fEnded;
       property Packets:TPasLLMOggPackets read fPackets;
       property CountPackets:TPasLLMInt32 read fCountPackets;
       property Pages:TPasLLMOggPages read fPages;
       property CountPages:TPasLLMInt32 read fCountPages;
       property Links:TPasLLMOggLinks read fLinks;
       property CountLinks:TPasLLMInt32 read fCountLinks;
     end;

     { TPasLLMOggWriter }

     // The pages of one logical stream, written to a growing byte buffer
     TPasLLMOggWriter=class
      public
       // A page is ended once its body holds about this many bytes
       const PageTarget=4096;
      private
       fOutput:TPasLLMUInt8DynamicArray;
       fOutputSize:TPasLLMSizeInt;
       fSerial:TPasLLMUInt32;
       fSequence:TPasLLMUInt32;
       fFirst:boolean;
       fLastWritten:boolean;
       fLacing:TPasLLMUInt8DynamicArray;
       fCountLacing:TPasLLMInt32;
       fBody:TPasLLMUInt8DynamicArray;
       fBodySize:TPasLLMInt32;
       fContinued:boolean;
       fGranule:TPasLLMInt64;
       fPagesWritten:TPasLLMInt64;
       procedure Append(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
       procedure WritePage(const aLast:boolean);
      public
       constructor Create(const aSerial:TPasLLMUInt32); reintroduce;
       destructor Destroy; override;
       // A packet of aSize bytes with the granule position after it; aFlush ends the page behind it (the headers
       // each want a page of their own), aLast marks the end of the stream and ends the page too
       procedure WritePacket(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;const aGranule:TPasLLMInt64;
                             const aFlush:boolean=false;const aLast:boolean=false);
       // Writes what is gathered as a page
       procedure Flush;
       // The pages written so far, trimmed to their size
       function Output:TPasLLMUInt8DynamicArray;
       // The CRC-32 of Ogg over aSize bytes, continuing aCRC
       class function CRC32(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;const aCRC:TPasLLMUInt32=0):TPasLLMUInt32; static;
      public
       property Serial:TPasLLMUInt32 read fSerial;
       property PagesWritten:TPasLLMInt64 read fPagesWritten;
     end;

// The codec of the Ogg stream at aData: the first packet of its first beginning-of-stream page decides.
function PasLLMOggDetectCodec(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):TPasLLMOggCodec;

// The signature the first packet of a codec starts with.
function PasLLMOggCodecSignature(const aCodec:TPasLLMOggCodec):TPasLLMRawByteString;

implementation

uses PasLLM.Audio;

// The CRC table of Ogg, filled once at initialization and unchanged afterwards.
type TPasLLMOggCRCTable=array[0..255] of TPasLLMUInt32;

var OggCRCTable:TPasLLMOggCRCTable;

// Fills the CRC table for the polynomial 04C11DB7, not reflected.
procedure InitializeOggCRCTable;
var Index,Bit:TPasLLMInt32;
    Value:TPasLLMUInt32;
begin
 for Index:=0 to 255 do begin
  Value:=TPasLLMUInt32(Index) shl 24;
  for Bit:=0 to 7 do begin
   if (Value and TPasLLMUInt32($80000000))<>0 then begin
    Value:=(Value shl 1) xor TPasLLMUInt32($04c11db7);
   end else begin
    Value:=Value shl 1;
   end;
  end;
  OggCRCTable[Index]:=Value;
 end;
end;

function PasLLMOggCodecSignature(const aCodec:TPasLLMOggCodec):TPasLLMRawByteString;
begin
 case aCodec of
  TPasLLMOggCodec.Opus:begin
   result:='OpusHead';
  end;
  TPasLLMOggCodec.Vorbis:begin
   result:=#1'vorbis';
  end;
  TPasLLMOggCodec.FLAC:begin
   result:=#$7f'FLAC';
  end;
  else begin
   result:='';
  end;
 end;
end;

function PasLLMOggDetectCodec(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt):TPasLLMOggCodec;
var Bytes:PPasLLMUInt8Array;
    Segments,Start:TPasLLMSizeInt;
    Codec:TPasLLMOggCodec;
    Signature:TPasLLMRawByteString;
begin

 result:=TPasLLMOggCodec.Unknown;
 Bytes:=aData;
 if (not assigned(Bytes)) or (aSize<(PasLLMOggPageHeaderSize+1)) then begin
  exit;
 end;

 // The first page has to begin a stream; its first packet starts behind the lacing values
 if (Bytes^[0]<>ord('O')) or (Bytes^[1]<>ord('g')) or (Bytes^[2]<>ord('g')) or (Bytes^[3]<>ord('S')) or
    (Bytes^[4]<>0) or ((Bytes^[5] and PasLLMOggFlagFirst)=0) then begin
  exit;
 end;
 Segments:=Bytes^[26];
 Start:=PasLLMOggPageHeaderSize+Segments;
 if Segments=0 then begin
  exit;
 end;

 // The signatures of the known codecs
 for Codec:=TPasLLMOggCodec.Opus to high(TPasLLMOggCodec) do begin
  Signature:=PasLLMOggCodecSignature(Codec);
  if ((Start+length(Signature))<=aSize) and (Bytes^[PasLLMOggPageHeaderSize]>=length(Signature)) and
     CompareMem(@Bytes^[Start],@Signature[1],length(Signature)) then begin
   result:=Codec;
   exit;
  end;
 end;

end;

{ TPasLLMOggReader }

constructor TPasLLMOggReader.Create(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;const aSignature:TPasLLMRawByteString;
                                    const aFollowChain:boolean);
begin
 inherited Create;
 fData:=aData;
 fSize:=aSize;
 if not assigned(fData) then begin
  fSize:=0;
 end;
 fPacketData:=nil;
 fPacketDataSize:=0;
 fPackets:=nil;
 fCountPackets:=0;
 fPages:=nil;
 fCountPages:=0;
 fLinks:=nil;
 fCountLinks:=0;
 fFound:=false;
 fEnded:=false;
 if length(aSignature)>0 then begin
  Parse(aSignature,aFollowChain);
 end;
 SetLength(fPackets,fCountPackets);
 SetLength(fPages,fCountPages);
 SetLength(fLinks,fCountLinks);
 fData:=nil;
 fSize:=0;
end;

destructor TPasLLMOggReader.Destroy;
begin
 fPacketData:=nil;
 fPackets:=nil;
 fPages:=nil;
 fLinks:=nil;
 inherited Destroy;
end;

function TPasLLMOggReader.PacketData(const aIndex:TPasLLMInt32):TPasLLMPointer;
begin
 if (aIndex>=0) and (aIndex<fCountPackets) and (fPackets[aIndex].Size>0) then begin
  result:=@fPacketData[fPackets[aIndex].Offset];
 end else begin
  result:=nil;
 end;
end;

// Whether a whole page with a right CRC lies at aPosition, and its size.
function TPasLLMOggReader.PageAt(const aPosition:TPasLLMSizeInt;out aPageSize:TPasLLMSizeInt):boolean;
var Segments,Index,BodySize:TPasLLMSizeInt;
    Stored,Computed:TPasLLMUInt32;
    Page:PPasLLMUInt8Array;
    Zero:TPasLLMUInt32;
begin

 result:=false;
 aPageSize:=0;
 if (aPosition+PasLLMOggPageHeaderSize)>fSize then begin
  exit;
 end;
 Page:=@fData^[aPosition];
 if (Page^[0]<>ord('O')) or (Page^[1]<>ord('g')) or (Page^[2]<>ord('g')) or (Page^[3]<>ord('S')) or (Page^[4]<>0) then begin
  exit;
 end;

 // Header, lacing values and body within the data
 Segments:=Page^[26];
 if (aPosition+(PasLLMOggPageHeaderSize+Segments))>fSize then begin
  exit;
 end;
 BodySize:=0;
 for Index:=0 to Segments-1 do begin
  inc(BodySize,Page^[PasLLMOggPageHeaderSize+Index]);
 end;
 aPageSize:=(PasLLMOggPageHeaderSize+Segments)+BodySize;
 if (aPosition+aPageSize)>fSize then begin
  exit;
 end;

 // The CRC over the page with its own field as zero
 Stored:=PasLLMAudioRead32LE(@Page^[22]);
 Zero:=0;
 Computed:=TPasLLMOggWriter.CRC32(Page,22);
 Computed:=TPasLLMOggWriter.CRC32(@Zero,4,Computed);
 Computed:=TPasLLMOggWriter.CRC32(@Page^[26],aPageSize-26,Computed);
 result:=Computed=Stored;

end;

procedure TPasLLMOggReader.AppendPacketData(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
begin
 if aSize<=0 then begin
  exit;
 end;
 if (fPacketDataSize+aSize)>length(fPacketData) then begin
  SetLength(fPacketData,((fPacketDataSize+aSize)*2)+16);
 end;
 Move(aData^,fPacketData[fPacketDataSize],aSize);
 inc(fPacketDataSize,aSize);
end;

procedure TPasLLMOggReader.AddPacket(const aOffset,aSize:TPasLLMSizeInt);
var Packet:PPasLLMOggPacket;
begin
 if fCountPackets>=length(fPackets) then begin
  SetLength(fPackets,(fCountPackets*2)+16);
 end;
 Packet:=@fPackets[fCountPackets];
 Packet^.Offset:=aOffset;
 Packet^.Size:=aSize;
 Packet^.Page:=fCountPages;
 Packet^.Link:=fCountLinks-1;
 inc(fCountPackets);
end;

procedure TPasLLMOggReader.AddPage(const aGranule:TPasLLMInt64;const aEndOfStream:boolean;const aFirstPacket:TPasLLMInt32);
var Page:PPasLLMOggPage;
begin
 if fCountPages>=length(fPages) then begin
  SetLength(fPages,(fCountPages*2)+16);
 end;
 Page:=@fPages[fCountPages];
 Page^.Granule:=aGranule;
 Page^.EndOfStream:=aEndOfStream;
 Page^.FirstPacket:=aFirstPacket;
 Page^.CountPackets:=fCountPackets-aFirstPacket;
 inc(fCountPages);
end;

procedure TPasLLMOggReader.AddLink(const aSerial:TPasLLMUInt32);
begin
 if fCountLinks>=length(fLinks) then begin
  SetLength(fLinks,(fCountLinks*2)+4);
 end;
 fLinks[fCountLinks].Serial:=aSerial;
 fLinks[fCountLinks].FirstPacket:=fCountPackets;
 inc(fCountLinks);
end;

procedure TPasLLMOggReader.Parse(const aSignature:TPasLLMRawByteString;const aFollowChain:boolean);
var Position,PageSize,BodyPosition,PartialStart:TPasLLMSizeInt;
    Segments,Index,Lacing,FirstPacket,LinkFirstPage:TPasLLMInt32;
    Flags:TPasLLMUInt8;
    Serial,Sequence,ExpectedSequence,CurrentSerial:TPasLLMUInt32;
    Granule:TPasLLMInt64;
    Page:PPasLLMUInt8Array;
    Partial,Skipping,HaveSequence,AudioBegun,LinkEnded,Beginning:boolean;
begin

 Position:=0;
 Partial:=false;
 PartialStart:=0;
 HaveSequence:=false;
 ExpectedSequence:=0;
 AudioBegun:=false;
 LinkEnded:=false;
 CurrentSerial:=0;
 LinkFirstPage:=0;
 while (Position+PasLLMOggPageHeaderSize)<=fSize do begin

  if not PageAt(Position,PageSize) then begin
   inc(Position);
   continue;
  end;
  Page:=@fData^[Position];
  Flags:=Page^[5];
  Granule:=TPasLLMInt64(PasLLMAudioRead64LE(@Page^[6]));
  Serial:=PasLLMAudioRead32LE(@Page^[14]);
  Sequence:=PasLLMAudioRead32LE(@Page^[18]);
  Segments:=Page^[26];
  BodyPosition:=(Position+PasLLMOggPageHeaderSize)+Segments;
  Beginning:=((Flags and PasLLMOggFlagFirst)<>0) and (Segments>0) and (Page^[PasLLMOggPageHeaderSize]>=length(aSignature)) and
             CompareMem(@fData^[BodyPosition],@aSignature[1],length(aSignature));

  // The choice of the logical stream, a further link of a chain after the end of the one before, and the end where
  // another stream begins after the audio
  if not fFound then begin
   if Beginning then begin
    fFound:=true;
    CurrentSerial:=Serial;
    AddLink(Serial);
    LinkFirstPage:=fCountPages;
   end else begin
    inc(Position,PageSize);
    continue;
   end;
  end else if (Serial<>CurrentSerial) or (LinkEnded and Beginning) then begin
   if aFollowChain and Beginning and (LinkEnded or AudioBegun) then begin
    CurrentSerial:=Serial;
    AddLink(Serial);
    LinkFirstPage:=fCountPages;
    if Partial then begin
     Partial:=false;
     fPacketDataSize:=PartialStart;
    end;
    HaveSequence:=false;
    AudioBegun:=false;
    LinkEnded:=false;
   end else if AudioBegun and ((Flags and PasLLMOggFlagFirst)<>0) then begin
    break;
   end else begin
    inc(Position,PageSize);
    continue;
   end;
  end else if LinkEnded then begin
   inc(Position,PageSize);
   continue;
  end;
  // The audio of a link has begun once a page of it before this one completed packets
  if fCountPages>LinkFirstPage then begin
   AudioBegun:=true;
  end;

  // A gap in the sequence or a page that does not continue the open packet loses that packet; without an open packet
  // PartialStart is the start of the last complete one, which has to stay
  if HaveSequence and (Sequence<>ExpectedSequence) and Partial then begin
   Partial:=false;
   fPacketDataSize:=PartialStart;
  end;
  if Partial and ((Flags and PasLLMOggFlagContinued)=0) then begin
   Partial:=false;
   fPacketDataSize:=PartialStart;
  end;
  Skipping:=((Flags and PasLLMOggFlagContinued)<>0) and (not Partial);
  HaveSequence:=true;
  ExpectedSequence:=Sequence+1;

  // The segments into packets
  FirstPacket:=fCountPackets;
  for Index:=0 to Segments-1 do begin
   Lacing:=Page^[PasLLMOggPageHeaderSize+Index];
   if Skipping then begin
    if Lacing<255 then begin
     Skipping:=false;
    end;
   end else begin
    if not Partial then begin
     PartialStart:=fPacketDataSize;
     Partial:=true;
    end;
    AppendPacketData(@fData^[BodyPosition],Lacing);
    if Lacing<255 then begin
     AddPacket(PartialStart,fPacketDataSize-PartialStart);
     Partial:=false;
    end;
   end;
   inc(BodyPosition,Lacing);
  end;
  if fCountPackets>FirstPacket then begin
   AddPage(Granule,(Flags and PasLLMOggFlagLast)<>0,FirstPacket);
  end;
  inc(Position,PageSize);

  // The end flag ends the link, and the stream unless a chain may follow
  if (Flags and PasLLMOggFlagLast)<>0 then begin
   fEnded:=true;
   if aFollowChain then begin
    LinkEnded:=true;
    if Partial then begin
     Partial:=false;
     fPacketDataSize:=PartialStart;
    end;
   end else begin
    break;
   end;
  end else begin
   fEnded:=false;
  end;

 end;
 if Partial then begin
  fPacketDataSize:=PartialStart;
 end;

end;

{ TPasLLMOggWriter }

constructor TPasLLMOggWriter.Create(const aSerial:TPasLLMUInt32);
begin
 inherited Create;
 fOutput:=nil;
 fOutputSize:=0;
 fSerial:=aSerial;
 fSequence:=0;
 fFirst:=true;
 fLastWritten:=false;
 fLacing:=nil;
 SetLength(fLacing,255);
 fCountLacing:=0;
 fBody:=nil;
 SetLength(fBody,PageTarget+(255*255));
 fBodySize:=0;
 fContinued:=false;
 fGranule:=-1;
 fPagesWritten:=0;
end;

destructor TPasLLMOggWriter.Destroy;
begin
 fOutput:=nil;
 fLacing:=nil;
 fBody:=nil;
 inherited Destroy;
end;

class function TPasLLMOggWriter.CRC32(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;const aCRC:TPasLLMUInt32):TPasLLMUInt32;
var Index:TPasLLMSizeInt;
    Data:PPasLLMUInt8Array;
begin
 result:=aCRC;
 Data:=aData;
 for Index:=0 to aSize-1 do begin
  result:=(result shl 8) xor OggCRCTable[((result shr 24) xor Data^[Index]) and $ff];
 end;
end;

procedure TPasLLMOggWriter.Append(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt);
begin
 if aSize<=0 then begin
  exit;
 end;
 if (fOutputSize+aSize)>length(fOutput) then begin
  SetLength(fOutput,((fOutputSize+aSize)*2)+4096);
 end;
 Move(aData^,fOutput[fOutputSize],aSize);
 inc(fOutputSize,aSize);
end;

procedure TPasLLMOggWriter.WritePage(const aLast:boolean);
var Header:array[0..PasLLMOggPageHeaderSize-1] of TPasLLMUInt8;
    Flags:TPasLLMUInt8;
    CRC:TPasLLMUInt32;
begin

 // Flags: continued packet, first page, last page
 Flags:=0;
 if fContinued then begin
  Flags:=Flags or PasLLMOggFlagContinued;
 end;
 if fFirst then begin
  Flags:=Flags or PasLLMOggFlagFirst;
 end;
 if aLast then begin
  Flags:=Flags or PasLLMOggFlagLast;
 end;

 // Header with a zero check sum, which the CRC over header, lacing values and body then fills
 Header[0]:=ord('O');
 Header[1]:=ord('g');
 Header[2]:=ord('g');
 Header[3]:=ord('S');
 Header[4]:=0;
 Header[5]:=Flags;
 PasLLMAudioWrite64LE(@Header[6],TPasLLMUInt64(fGranule));
 PasLLMAudioWrite32LE(@Header[14],fSerial);
 PasLLMAudioWrite32LE(@Header[18],fSequence);
 PasLLMAudioWrite32LE(@Header[22],0);
 Header[26]:=TPasLLMUInt8(fCountLacing);
 CRC:=CRC32(@Header[0],PasLLMOggPageHeaderSize);
 CRC:=CRC32(@fLacing[0],fCountLacing,CRC);
 if fBodySize>0 then begin
  CRC:=CRC32(@fBody[0],fBodySize,CRC);
 end;
 PasLLMAudioWrite32LE(@Header[22],CRC);

 // The page, then the state for the next one
 Append(@Header[0],PasLLMOggPageHeaderSize);
 if fCountLacing>0 then begin
  Append(@fLacing[0],fCountLacing);
 end;
 if fBodySize>0 then begin
  Append(@fBody[0],fBodySize);
 end;
 inc(fSequence);
 inc(fPagesWritten);
 fFirst:=false;
 fContinued:=false;
 fCountLacing:=0;
 fBodySize:=0;
 fGranule:=-1;
 if aLast then begin
  fLastWritten:=true;
 end;

end;

procedure TPasLLMOggWriter.WritePacket(const aData:TPasLLMPointer;const aSize:TPasLLMSizeInt;const aGranule:TPasLLMInt64;
                                       const aFlush,aLast:boolean);
var Remain:TPasLLMSizeInt;
    Segment:TPasLLMInt32;
    Data:PPasLLMUInt8Array;
    Started:boolean;
begin

 if fLastWritten then begin
  exit;
 end;
 Data:=aData;
 Remain:=aSize;
 if Remain<0 then begin
  Remain:=0;
 end;
 Started:=false;
 repeat

  // A full page goes out; where the packet has begun on it, the next page continues it
  if fCountLacing>=255 then begin
   WritePage(false);
   fContinued:=Started;
  end;
  Started:=true;

  // The next segment of up to 255 bytes
  if Remain<255 then begin
   Segment:=Remain;
  end else begin
   Segment:=255;
  end;
  fLacing[fCountLacing]:=TPasLLMUInt8(Segment);
  inc(fCountLacing);
  if Segment>0 then begin
   Move(Data^[0],fBody[fBodySize],Segment);
   inc(fBodySize,Segment);
   Data:=@Data^[Segment];
  end;
  dec(Remain,Segment);

  // A segment of fewer than 255 bytes ends the packet, even an empty one after a multiple of 255
 until Segment<255;

 fGranule:=aGranule;
 if aFlush or aLast or (fBodySize>=PageTarget) then begin
  WritePage(aLast);
 end;

end;

procedure TPasLLMOggWriter.Flush;
begin
 if (fCountLacing>0) and (not fLastWritten) then begin
  WritePage(false);
 end;
end;

function TPasLLMOggWriter.Output:TPasLLMUInt8DynamicArray;
begin
 result:=copy(fOutput,0,fOutputSize);
end;

initialization
 InitializeOggCRCTable;
end.
