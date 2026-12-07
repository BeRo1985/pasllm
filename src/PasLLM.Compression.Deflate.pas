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
unit PasLLM.Compression.Deflate;
{$i PasLLM.inc}

// zlib does the work where it comes with the target: through the zlib unit of FPC on Linux and Android and through
// System.ZLib in Delphi. Everywhere else, and with PasLLMPureImageCodecs, the Pascal implementation below is used.
{$if (not defined(PasLLMPureImageCodecs)) and (((not defined(fpc)) or defined(Linux)) or defined(Android))}
 {$define PasLLMDeflateZLib}
{$ifend}

interface

uses PasLLM.Types;

type // Compression effort of the encoder, from storing the data without compression to the longest search, matching
     // the zlib levels 0 to 9
     TPasLLMDeflateMode=
      (
       None=0,
       VeryFast=1,
       Faster=2,
       Fast=3,
       FasterThanMedium=4,
       Medium=5,
       SlowerThanMedium=6,
       MoreSlowerThanMedium=7,
       YetMoreSlowerThanMedium=8,
       Slow=9
      );

     PPasLLMDeflateMode=^TPasLLMDeflateMode;

// Compresses aInSize bytes into a raw deflate stream or, with aWithHeader, into a zlib stream with its Adler-32
// checksum. The result is false only if the compressor fails.
function PasLLMDeflate(const aInData:TPasLLMPointer;const aInSize:TPasLLMSizeInt;out aDestData:TPasLLMUInt8DynamicArray;const aMode:TPasLLMDeflateMode;const aWithHeader:boolean):boolean;

// Decompresses a raw deflate stream or, with aParseHeader, a zlib stream whose Adler-32 checksum is verified. Bytes
// after the end of a complete stream are ignored, as zlib does; truncated or corrupt data give false and an empty
// result.
function PasLLMInflate(const aInData:TPasLLMPointer;const aInSize:TPasLLMSizeInt;out aDestData:TPasLLMUInt8DynamicArray;const aParseHeader:boolean):boolean;

implementation

uses {$ifdef PasLLMDeflateZLib}
      {$ifdef fpc}
       zlib,
      {$else}
       System.ZLib,
      {$endif}
     {$endif}
     SysUtils;

{$ifdef PasLLMDeflateZLib}
// The size of the pieces of input and output handed to zlib, whose counters are 32 bits wide
const ZLibPieceSize=TPasLLMSizeInt(1) shl 30;

      // The smallest free space at the end of the output before zlib runs again
      ZLibOutputReserve=65536;
{$else}
// The length codes of the deflate format: symbol, count of extra bits, shortest and longest length
const LengthCodes:array[0..28,0..3] of TPasLLMUInt32=
       (
        (257,0,3,3),
        (258,0,4,4),
        (259,0,5,5),
        (260,0,6,6),
        (261,0,7,7),
        (262,0,8,8),
        (263,0,9,9),
        (264,0,10,10),
        (265,1,11,12),
        (266,1,13,14),
        (267,1,15,16),
        (268,1,17,18),
        (269,2,19,22),
        (270,2,23,26),
        (271,2,27,30),
        (272,2,31,34),
        (273,3,35,42),
        (274,3,43,50),
        (275,3,51,58),
        (276,3,59,66),
        (277,4,67,82),
        (278,4,83,98),
        (279,4,99,114),
        (280,4,115,130),
        (281,5,131,162),
        (282,5,163,194),
        (283,5,195,226),
        (284,5,227,257),
        (285,0,258,258)
       );

      // The distance codes of the deflate format: code, count of extra bits, shortest and longest distance
      DistanceCodes:array[0..29,0..3] of TPasLLMUInt32=
       (
        (0,0,1,1),
        (1,0,2,2),
        (2,0,3,3),
        (3,0,4,4),
        (4,1,5,6),
        (5,1,7,8),
        (6,2,9,12),
        (7,2,13,16),
        (8,3,17,24),
        (9,3,25,32),
        (10,4,33,48),
        (11,4,49,64),
        (12,5,65,96),
        (13,5,97,128),
        (14,6,129,192),
        (15,6,193,256),
        (16,7,257,384),
        (17,7,385,512),
        (18,8,513,768),
        (19,8,769,1024),
        (20,9,1025,1536),
        (21,9,1537,2048),
        (22,10,2049,3072),
        (23,10,3073,4096),
        (24,11,4097,6144),
        (25,11,6145,8192),
        (26,12,8193,12288),
        (27,12,12289,16384),
        (28,13,16385,24576),
        (29,13,24577,32768)
       );

      // The order in which a dynamic block transmits the code lengths of the code length alphabet
      CodeLengthOrder:array[0..18] of TPasLLMUInt8=
       (
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
       );

type // A canonical Huffman code for the decoder: the count of codes per length and the symbols in code order
     TPasLLMInflateTree=record
      Table:array[0..15] of TPasLLMUInt16;
      Translation:array[0..287] of TPasLLMUInt16;
     end;

     PPasLLMInflateTree=^TPasLLMInflateTree;

     // Raised inside the decoder for every malformed or truncated stream, turned into false by PasLLMInflate
     EPasLLMInflate=class(Exception);

     // Positions in the input as the encoder keeps them in its hash and chain tables
     TPasLLMDeflatePositions=array of TPasLLMSizeInt;

// Tables filled once at initialization and left unchanged afterwards: the index into LengthCodes for each length,
// the index into DistanceCodes for each distance and every byte with its bits in reverse order
var LengthCodesLookUpTable:array[0..258] of TPasLLMInt32;
    DistanceCodesLookUpTable:array[0..32768] of TPasLLMInt32;
    MirrorBytes:array[0..255] of TPasLLMUInt8;

// Fills the lookup tables of the encoder
procedure InitializeLookUpTables;
var Index,ValueIndex,First,BitIndex:TPasLLMInt32;
    Value:TPasLLMUInt32;
begin

 // Lengths below three map to the first code, they are never emitted
 for Index:=0 to length(LengthCodes)-1 do begin
  if Index=0 then begin
   First:=0;
  end else begin
   First:=LengthCodes[Index,2];
  end;
  for ValueIndex:=First to LengthCodes[Index,3] do begin
   LengthCodesLookUpTable[ValueIndex]:=Index;
  end;
 end;

 // Distances, with distance zero mapped to the first code
 for Index:=0 to length(DistanceCodes)-1 do begin
  if Index=0 then begin
   First:=0;
  end else begin
   First:=DistanceCodes[Index,2];
  end;
  for ValueIndex:=First to DistanceCodes[Index,3] do begin
   DistanceCodesLookUpTable[ValueIndex]:=Index;
  end;
 end;

 // Huffman codes go into the stream starting with their most significant bit
 for Index:=0 to 255 do begin
  Value:=0;
  for BitIndex:=0 to 7 do begin
   if (Index and (1 shl BitIndex))<>0 then begin
    Value:=Value or (TPasLLMUInt32(1) shl (7-BitIndex));
   end;
  end;
  MirrorBytes[Index]:=Value;
 end;

end;

// The Adler-32 checksum of the zlib format
function Adler32(const aData:TPasLLMPointer;const aLength:TPasLLMSizeInt):TPasLLMUInt32;
const Base=65521;
      MaximumCountAtOnce=5552;
var Data:PPasLLMUInt8;
    Remain,ToDo,Index:TPasLLMSizeInt;
    Sum1,Sum2:TPasLLMUInt32;
begin

 Sum1:=1;
 Sum2:=0;
 Data:=aData;
 Remain:=aLength;
 while Remain>0 do begin

  // The sums are reduced before they could overflow
  if Remain<MaximumCountAtOnce then begin
   ToDo:=Remain;
  end else begin
   ToDo:=MaximumCountAtOnce;
  end;
  dec(Remain,ToDo);
  for Index:=1 to ToDo do begin
   inc(Sum1,Data^);
   inc(Sum2,Sum1);
   inc(Data);
  end;
  Sum1:=Sum1 mod Base;
  Sum2:=Sum2 mod Base;

 end;

 result:=(Sum2 shl 16) or Sum1;

end;
{$endif}

function PasLLMDeflate(const aInData:TPasLLMPointer;const aInSize:TPasLLMSizeInt;out aDestData:TPasLLMUInt8DynamicArray;const aMode:TPasLLMDeflateMode;const aWithHeader:boolean):boolean;
{$ifdef PasLLMDeflateZLib}
var Stream:z_stream;
    Status,Flush:TPasLLMInt32;
    Count,Remaining,Piece,Capacity:TPasLLMSizeInt;
    Input:PPasLLMUInt8;
begin

 result:=false;
 aDestData:=nil;
 if (aInSize<0) or ((aInSize>0) and (not assigned(aInData))) then begin
  exit;
 end;

 // A raw stream uses a negative window size, both use the memory level of the zlib default stream
 FillChar(Stream,SizeOf(z_stream),#0);
 if aWithHeader then begin
  Status:=deflateInit(Stream,ord(aMode));
 end else begin
  Status:=deflateInit2(Stream,ord(aMode),Z_DEFLATED,-15,9,Z_DEFAULT_STRATEGY);
 end;
 if Status<>Z_OK then begin
  exit;
 end;

 try

  Input:=aInData;
  Remaining:=aInSize;
  Count:=0;
  Capacity:=ZLibOutputReserve+(aInSize shr 1);
  SetLength(aDestData,Capacity);
  repeat

   // Hand over the next piece of input once zlib has taken the previous one
   if (Stream.avail_in=0) and (Remaining>0) then begin
    if Remaining<ZLibPieceSize then begin
     Piece:=Remaining;
    end else begin
     Piece:=ZLibPieceSize;
    end;
    Stream.next_in:=TPasLLMPointer(Input);
    Stream.avail_in:=TPasLLMUInt32(Piece);
    inc(Input,Piece);
    dec(Remaining,Piece);
   end;
   if Remaining=0 then begin
    Flush:=Z_FINISH;
   end else begin
    Flush:=Z_NO_FLUSH;
   end;

   // Keep room at the end of the output, doubling it when it runs short
   if (Capacity-Count)<ZLibOutputReserve then begin
    Capacity:=(Capacity*2)+ZLibOutputReserve;
    SetLength(aDestData,Capacity);
   end;
   if (Capacity-Count)<ZLibPieceSize then begin
    Piece:=Capacity-Count;
   end else begin
    Piece:=ZLibPieceSize;
   end;
   Stream.next_out:=TPasLLMPointer(@aDestData[Count]);
   Stream.avail_out:=TPasLLMUInt32(Piece);

   // Compress, any status other than progress or the end is an error
   Status:=deflate(Stream,Flush);
   inc(Count,Piece-TPasLLMSizeInt(Stream.avail_out));
   if (Status<>Z_OK) and (Status<>Z_STREAM_END) then begin
    break;
   end;

  until Status=Z_STREAM_END;

  if Status=Z_STREAM_END then begin
   SetLength(aDestData,Count);
   result:=true;
  end;

 finally
  deflateEnd(Stream);
 end;

 if not result then begin
  aDestData:=nil;
 end;

end;
{$else}
const HashBits=16;
      HashSize=1 shl HashBits;
      HashMask=HashSize-1;
      HashShift=32-HashBits;
      WindowSize=32768;
      WindowMask=WindowSize-1;
      MinMatch=3;
      MaxOffset=32768;
      StoredBlockSize=65535;
var Input:PPasLLMUInt8Array;
    OutputCount:TPasLLMSizeInt;
    OutputBits,CountOutputBits:TPasLLMUInt32;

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

 // Appends one byte at a byte boundary
 procedure OutputByte(const aValue:TPasLLMUInt32);
 begin
  EnsureOutput(1);
  aDestData[OutputCount]:=aValue and $ff;
  inc(OutputCount);
 end;

 // Appends bits, least significant first, and writes every full byte
 procedure DoOutputBits(const aBits,aCountBits:TPasLLMUInt32);
 begin
  OutputBits:=OutputBits or (aBits shl CountOutputBits);
  inc(CountOutputBits,aCountBits);
  while CountOutputBits>=8 do begin
   OutputByte(OutputBits);
   OutputBits:=OutputBits shr 8;
   dec(CountOutputBits,8);
  end;
 end;

 // Appends a literal with the fixed Huffman code
 procedure DoOutputLiteral(const aValue:TPasLLMUInt8);
 begin
  case aValue of
   0..143:begin
    DoOutputBits(MirrorBytes[$30+aValue],8);
   end;
   else begin
    DoOutputBits((TPasLLMUInt32(MirrorBytes[$90+(aValue-144)]) shl 1) or 1,9);
   end;
  end;
 end;

 // Appends a copy of aLength bytes from aDistance bytes back, split into lengths the format can express
 procedure DoOutputCopy(const aDistance,aLength:TPasLLMUInt32);
 var Remain,ToDo,Index:TPasLLMUInt32;
 begin
  Remain:=aLength;
  while Remain>0 do begin

   // A rest of one or two bytes would be too short, so leave at least three for the next copy
   case Remain of
    0..258:begin
     ToDo:=Remain;
    end;
    259..260:begin
     ToDo:=Remain-3;
    end;
    else begin
     ToDo:=258;
    end;
   end;
   dec(Remain,ToDo);

   // Length symbol and its extra bits
   Index:=LengthCodesLookUpTable[ToDo];
   if LengthCodes[Index,0]<=279 then begin
    DoOutputBits(MirrorBytes[(LengthCodes[Index,0]-256) shl 1],7);
   end else begin
    DoOutputBits(MirrorBytes[$c0+(LengthCodes[Index,0]-280)],8);
   end;
   if LengthCodes[Index,1]<>0 then begin
    DoOutputBits(ToDo-LengthCodes[Index,2],LengthCodes[Index,1]);
   end;

   // Distance code and its extra bits
   Index:=DistanceCodesLookUpTable[aDistance];
   DoOutputBits(MirrorBytes[DistanceCodes[Index,0] shl 3],5);
   if DistanceCodes[Index,1]<>0 then begin
    DoOutputBits(aDistance-DistanceCodes[Index,2],DistanceCodes[Index,1]);
   end;

  end;
 end;

 // Starts the only block: final, with the fixed Huffman codes
 procedure OutputStartBlock;
 begin
  DoOutputBits(1,1);
  DoOutputBits(1,2);
 end;

 // Ends the block and pads the last byte with zero bits
 procedure OutputEndBlock;
 begin
  DoOutputBits(0,7);
  DoOutputBits(0,7);
 end;

 // The hash of the three bytes at aPosition
 function HashAt(const aPosition:TPasLLMSizeInt):TPasLLMUInt32;
 var Value:TPasLLMUInt32;
 begin
  Value:=(TPasLLMUInt32(Input^[aPosition]) or (TPasLLMUInt32(Input^[aPosition+1]) shl 8)) or
         (TPasLLMUInt32(Input^[aPosition+2]) shl 16);
  result:=((Value*TPasLLMUInt32($1e35a7bd)) shr HashShift) and HashMask;
 end;

 // Stores the input in blocks without compression
 procedure OutputStoredBlocks;
 var Position,Piece:TPasLLMSizeInt;
     Final:boolean;
 begin
  Position:=0;
  repeat

   // Each block holds at most 65535 bytes, the last one carries the final flag
   Piece:=aInSize-Position;
   if Piece>StoredBlockSize then begin
    Piece:=StoredBlockSize;
   end;
   Final:=(Position+Piece)>=aInSize;

   // Block header at a byte boundary, then the length and its complement
   if Final then begin
    OutputByte(1);
   end else begin
    OutputByte(0);
   end;
   OutputByte(Piece and $ff);
   OutputByte((Piece shr 8) and $ff);
   OutputByte((not Piece) and $ff);
   OutputByte(((not Piece) shr 8) and $ff);

   // The data itself
   if Piece>0 then begin
    EnsureOutput(Piece);
    Move(Input^[Position],aDestData[OutputCount],Piece);
    inc(OutputCount,Piece);
   end;
   inc(Position,Piece);

  until Final;
 end;

var Position,EndPosition,EndSearchPosition,Head,CurrentPossibleMatch,Offset,Index:TPasLLMSizeInt;
    BestMatchDistance,BestMatchLength,MatchLength,CheckSum,Step,MaxSteps,SkipStrength,
    UnsuccessfulFindMatchAttempts,HashIndex:TPasLLMUInt32;
    HashTable,ChainTable:TPasLLMDeflatePositions;
begin

 result:=false;
 aDestData:=nil;
 if (aInSize<0) or ((aInSize>0) and (not assigned(aInData))) then begin
  exit;
 end;

 Input:=aInData;
 OutputCount:=0;
 OutputBits:=0;
 CountOutputBits:=0;
 SetLength(aDestData,(aInSize shr 1)+64);

 if aMode<>TPasLLMDeflateMode.None then begin

  // The longer the hash chains are followed, the better and slower the compression
  MaxSteps:=TPasLLMUInt32(1) shl ord(aMode);
  SkipStrength:=(32-9)+ord(aMode);
  if SkipStrength<32 then begin
   UnsuccessfulFindMatchAttempts:=TPasLLMUInt32(1) shl SkipStrength;
  end else begin
   UnsuccessfulFindMatchAttempts:=0;
  end;

  // zlib header with the flags of the default compression
  if aWithHeader then begin
   DoOutputBits($78,8);
   DoOutputBits($9c,8);
  end;
  OutputStartBlock;

  // Empty hash table and chains, -1 marks a free entry
  SetLength(HashTable,HashSize);
  SetLength(ChainTable,WindowSize);
  for Index:=0 to HashSize-1 do begin
   HashTable[Index]:=-1;
  end;
  for Index:=0 to WindowSize-1 do begin
   ChainTable[Index]:=-1;
  end;

  Position:=0;
  EndPosition:=aInSize;
  EndSearchPosition:=aInSize-MinMatch;
  while Position<EndSearchPosition do begin

   // Follow the chain of earlier positions with the same hash and keep the longest match
   HashIndex:=HashAt(Position);
   Head:=HashTable[HashIndex];
   CurrentPossibleMatch:=Head;
   BestMatchDistance:=0;
   BestMatchLength:=1;
   Step:=0;
   while ((CurrentPossibleMatch>=0) and
          (Position>CurrentPossibleMatch)) and
         ((Position-CurrentPossibleMatch)<MaxOffset) do begin

    if ((Input^[Position]=Input^[CurrentPossibleMatch]) and
        (Input^[Position+1]=Input^[CurrentPossibleMatch+1])) and
       (Input^[Position+2]=Input^[CurrentPossibleMatch+2]) then begin

     // A candidate can only win if it also matches at the end of the best match so far
     if (BestMatchLength<=(EndPosition-Position)) and
        (Input^[(Position+BestMatchLength)-1]=Input^[(CurrentPossibleMatch+BestMatchLength)-1]) then begin
      MatchLength:=MinMatch;
      while ((Position+MatchLength)<EndPosition) and
            (Input^[Position+MatchLength]=Input^[CurrentPossibleMatch+MatchLength]) do begin
       inc(MatchLength);
      end;
      if BestMatchLength<MatchLength then begin
       BestMatchDistance:=Position-CurrentPossibleMatch;
       BestMatchLength:=MatchLength;
      end;
     end;

    end;

    inc(Step);
    if Step<MaxSteps then begin
     CurrentPossibleMatch:=ChainTable[CurrentPossibleMatch and WindowMask];
    end else begin
     break;
    end;

   end;

   // Emit the match, or literals, more of them in a row after long runs without a match
   if (BestMatchDistance>0) and (BestMatchLength>1) then begin
    DoOutputCopy(BestMatchDistance,BestMatchLength);
   end else begin
    if SkipStrength>31 then begin
     DoOutputLiteral(Input^[Position]);
    end else begin
     Step:=UnsuccessfulFindMatchAttempts shr SkipStrength;
     Offset:=0;
     while (Offset<Step) and ((Position+Offset)<EndSearchPosition) do begin
      DoOutputLiteral(Input^[Position+Offset]);
      inc(Offset);
     end;
     BestMatchLength:=Offset;
     if UnsuccessfulFindMatchAttempts<TPasLLMUInt32($ffffffff) then begin
      inc(UnsuccessfulFindMatchAttempts);
     end;
    end;
   end;

   // Enter the position into the hash table and its chain
   HashTable[HashIndex]:=Position;
   ChainTable[Position and WindowMask]:=Head;

   // Enter the positions covered by the emitted bytes as well, then move on
   inc(Position);
   dec(BestMatchLength);
   while (BestMatchLength>0) and (Position<EndSearchPosition) do begin
    HashIndex:=HashAt(Position);
    Head:=HashTable[HashIndex];
    HashTable[HashIndex]:=Position;
    ChainTable[Position and WindowMask]:=Head;
    inc(Position);
    dec(BestMatchLength);
   end;
   inc(Position,BestMatchLength);

  end;

  // The last bytes are too few for a match
  while Position<EndPosition do begin
   DoOutputLiteral(Input^[Position]);
   inc(Position);
  end;

  OutputEndBlock;

 end else begin

  // zlib header with the flags of storing without compression
  if aWithHeader then begin
   OutputByte($78);
   OutputByte($01);
  end;
  OutputStoredBlocks;

 end;

 // Adler-32 of the uncompressed data, most significant byte first
 if aWithHeader then begin
  CheckSum:=Adler32(aInData,aInSize);
  OutputByte(CheckSum shr 24);
  OutputByte(CheckSum shr 16);
  OutputByte(CheckSum shr 8);
  OutputByte(CheckSum);
 end;

 SetLength(aDestData,OutputCount);
 result:=true;

end;
{$endif}

function PasLLMInflate(const aInData:TPasLLMPointer;const aInSize:TPasLLMSizeInt;out aDestData:TPasLLMUInt8DynamicArray;const aParseHeader:boolean):boolean;
{$ifdef PasLLMDeflateZLib}
var Stream:z_stream;
    Status:TPasLLMInt32;
    Count,Remaining,Piece,Capacity:TPasLLMSizeInt;
    Input:PPasLLMUInt8;
begin

 result:=false;
 aDestData:=nil;
 if (aInSize<=0) or (not assigned(aInData)) then begin
  exit;
 end;

 // A raw stream uses a negative window size
 FillChar(Stream,SizeOf(z_stream),#0);
 if aParseHeader then begin
  Status:=inflateInit(Stream);
 end else begin
  Status:=inflateInit2(Stream,-15);
 end;
 if Status<>Z_OK then begin
  exit;
 end;

 try

  Input:=aInData;
  Remaining:=aInSize;
  Count:=0;
  if aInSize<(high(TPasLLMSizeInt) div 8) then begin
   Capacity:=(aInSize*4)+ZLibOutputReserve;
  end else begin
   Capacity:=aInSize;
  end;
  SetLength(aDestData,Capacity);
  repeat

   // Hand over the next piece of input once zlib has taken the previous one
   if (Stream.avail_in=0) and (Remaining>0) then begin
    if Remaining<ZLibPieceSize then begin
     Piece:=Remaining;
    end else begin
     Piece:=ZLibPieceSize;
    end;
    Stream.next_in:=TPasLLMPointer(Input);
    Stream.avail_in:=TPasLLMUInt32(Piece);
    inc(Input,Piece);
    dec(Remaining,Piece);
   end;

   // Keep room at the end of the output, doubling it when it runs short
   if (Capacity-Count)<ZLibOutputReserve then begin
    Capacity:=(Capacity*2)+ZLibOutputReserve;
    SetLength(aDestData,Capacity);
   end;
   if (Capacity-Count)<ZLibPieceSize then begin
    Piece:=Capacity-Count;
   end else begin
    Piece:=ZLibPieceSize;
   end;
   Stream.next_out:=TPasLLMPointer(@aDestData[Count]);
   Stream.avail_out:=TPasLLMUInt32(Piece);

   // Decompress; running out of input with room left in the output means the stream is truncated
   Status:=inflate(Stream,Z_NO_FLUSH);
   inc(Count,Piece-TPasLLMSizeInt(Stream.avail_out));
   if ((Status=Z_OK) and ((Stream.avail_in=0) and (Remaining=0))) and (Stream.avail_out>0) then begin
    Status:=Z_BUF_ERROR;
   end;

  until Status<>Z_OK;

  // A complete stream counts, whatever follows it in the input
  if Status=Z_STREAM_END then begin
   SetLength(aDestData,Count);
   result:=true;
  end;

 finally
  inflateEnd(Stream);
 end;

 if not result then begin
  aDestData:=nil;
 end;

end;
{$else}
var Input:PPasLLMUInt8Array;
    SourcePosition,SourceEnd,DestCount:TPasLLMSizeInt;
    Tag,BitCount:TPasLLMUInt32;
    LengthBits,DistanceBits:array[0..29] of TPasLLMUInt8;
    LengthBase,DistanceBase:array[0..29] of TPasLLMUInt16;
    SymbolLengthTree,DistanceTree,FixedSymbolLengthTree,FixedDistanceTree:TPasLLMInflateTree;

 // Gives up on the stream
 procedure RaiseError;
 begin
  raise EPasLLMInflate.Create('Invalid or truncated deflate stream');
 end;

 // Makes room for aCount more bytes of output, doubling the buffer when it runs short
 procedure EnsureOutput(const aCount:TPasLLMSizeInt);
 var Capacity:TPasLLMSizeInt;
 begin
  if (DestCount+aCount)>length(aDestData) then begin
   Capacity:=(length(aDestData)*2)+16;
   if Capacity<(DestCount+aCount) then begin
    Capacity:=DestCount+aCount;
   end;
   SetLength(aDestData,Capacity);
  end;
 end;

 // Fills the extra bit counts and the base values of the length or distance codes
 procedure BuildBitsBase(var aBits:array of TPasLLMUInt8;var aBase:array of TPasLLMUInt16;const aDelta,aFirst:TPasLLMInt32);
 var Index,Sum:TPasLLMInt32;
 begin
  for Index:=0 to aDelta-1 do begin
   aBits[Index]:=0;
  end;
  for Index:=0 to (30-aDelta)-1 do begin
   aBits[Index+aDelta]:=Index div aDelta;
  end;
  Sum:=aFirst;
  for Index:=0 to 29 do begin
   aBase[Index]:=Sum;
   inc(Sum,TPasLLMInt32(1) shl aBits[Index]);
  end;
 end;

 // The fixed Huffman codes of block type 1
 procedure BuildFixedTrees(var aLengthTree,aDistanceTree:TPasLLMInflateTree);
 var Index:TPasLLMInt32;
 begin

  // Literals and lengths: 24 codes of 7 bits, 152 of 8 bits and 112 of 9 bits
  for Index:=0 to 6 do begin
   aLengthTree.Table[Index]:=0;
  end;
  aLengthTree.Table[7]:=24;
  aLengthTree.Table[8]:=152;
  aLengthTree.Table[9]:=112;
  for Index:=10 to 15 do begin
   aLengthTree.Table[Index]:=0;
  end;
  for Index:=0 to 23 do begin
   aLengthTree.Translation[Index]:=256+Index;
  end;
  for Index:=0 to 143 do begin
   aLengthTree.Translation[24+Index]:=Index;
  end;
  for Index:=0 to 7 do begin
   aLengthTree.Translation[168+Index]:=280+Index;
  end;
  for Index:=0 to 111 do begin
   aLengthTree.Translation[176+Index]:=144+Index;
  end;

  // Distances: 32 codes of 5 bits
  for Index:=0 to 15 do begin
   aDistanceTree.Table[Index]:=0;
  end;
  aDistanceTree.Table[5]:=32;
  for Index:=0 to 31 do begin
   aDistanceTree.Translation[Index]:=Index;
  end;

 end;

 // Builds a canonical code from aCount code lengths and rejects over-subscribed codes
 procedure BuildTree(var aTree:TPasLLMInflateTree;const aLengths:PPasLLMUInt8Array;const aCount:TPasLLMInt32);
 var Offsets:array[0..15] of TPasLLMUInt16;
     Index,Left:TPasLLMInt32;
     Sum:TPasLLMUInt32;
 begin

  // Count the codes per length
  for Index:=0 to 15 do begin
   aTree.Table[Index]:=0;
  end;
  for Index:=0 to aCount-1 do begin
   inc(aTree.Table[aLengths^[Index]]);
  end;
  aTree.Table[0]:=0;

  // More codes of a length than the shorter ones leave room for cannot be decoded
  Left:=1;
  for Index:=1 to 15 do begin
   Left:=(Left*2)-aTree.Table[Index];
   if Left<0 then begin
    RaiseError;
   end;
  end;

  // Symbols in code order
  Sum:=0;
  for Index:=0 to 15 do begin
   Offsets[Index]:=Sum;
   inc(Sum,aTree.Table[Index]);
  end;
  for Index:=0 to aCount-1 do begin
   if aLengths^[Index]<>0 then begin
    aTree.Translation[Offsets[aLengths^[Index]]]:=Index;
    inc(Offsets[aLengths^[Index]]);
   end;
  end;

 end;

 // The next bit of the stream, least significant bit of each byte first
 function GetBit:TPasLLMUInt32;
 begin
  if BitCount=0 then begin
   if SourcePosition>=SourceEnd then begin
    RaiseError;
   end;
   Tag:=Input^[SourcePosition];
   inc(SourcePosition);
   BitCount:=7;
  end else begin
   dec(BitCount);
  end;
  result:=Tag and 1;
  Tag:=Tag shr 1;
 end;

 // aNum bits as a number, least significant bit first, plus aBase
 function ReadBits(const aNum,aBase:TPasLLMUInt32):TPasLLMUInt32;
 var Limit,Mask:TPasLLMUInt32;
 begin
  result:=0;
  if aNum<>0 then begin
   Limit:=TPasLLMUInt32(1) shl aNum;
   Mask:=1;
   while Mask<Limit do begin
    if GetBit<>0 then begin
     inc(result,Mask);
    end;
    Mask:=Mask shl 1;
   end;
  end;
  inc(result,aBase);
 end;

 // Decodes one symbol bit by bit; a bit sequence without a code ends the stream with an error
 function DecodeSymbol(const aTree:TPasLLMInflateTree):TPasLLMUInt32;
 var Sum,Code,Length:TPasLLMInt32;
 begin
  Sum:=0;
  Code:=0;
  Length:=0;
  repeat
   Code:=(Code*2)+TPasLLMInt32(GetBit);
   inc(Length);
   if Length>15 then begin
    RaiseError;
   end;
   inc(Sum,aTree.Table[Length]);
   dec(Code,aTree.Table[Length]);
  until Code<0;
  result:=aTree.Translation[Sum+Code];
 end;

 // Reads the code lengths of a dynamic block and builds both of its codes
 procedure DecodeTrees(var aLengthTree,aDistanceTree:TPasLLMInflateTree);
 var CodeTree:TPasLLMInflateTree;
     Lengths:array[0..319] of TPasLLMUInt8;
     LiteralCount,DistanceCount,CodeLengthCount,Index,Num,Count,Symbol,Previous:TPasLLMUInt32;
 begin

  // Counts of the three alphabets, at most 286 literal/length and 30 distance codes
  LiteralCount:=ReadBits(5,257);
  DistanceCount:=ReadBits(5,1);
  CodeLengthCount:=ReadBits(4,4);
  if (LiteralCount>286) or (DistanceCount>30) then begin
   RaiseError;
  end;

  // The code for the code lengths
  FillChar(Lengths,SizeOf(Lengths),#0);
  for Index:=0 to CodeLengthCount-1 do begin
   Lengths[CodeLengthOrder[Index]]:=ReadBits(3,0);
  end;
  BuildTree(CodeTree,@Lengths[0],19);

  // The code lengths of both codes, with runs that must not cross the end
  Num:=0;
  while Num<(LiteralCount+DistanceCount) do begin
   Symbol:=DecodeSymbol(CodeTree);
   case Symbol of
    16:begin
     if Num=0 then begin
      RaiseError;
     end;
     Previous:=Lengths[Num-1];
     Count:=ReadBits(2,3);
    end;
    17:begin
     Previous:=0;
     Count:=ReadBits(3,3);
    end;
    18:begin
     Previous:=0;
     Count:=ReadBits(7,11);
    end;
    else begin
     Previous:=Symbol;
     Count:=1;
    end;
   end;
   if (Num+Count)>(LiteralCount+DistanceCount) then begin
    RaiseError;
   end;
   while Count>0 do begin
    Lengths[Num]:=Previous;
    inc(Num);
    dec(Count);
   end;
  end;

  // Without a code for the end of the block the block could never end
  if Lengths[256]=0 then begin
   RaiseError;
  end;
  BuildTree(aLengthTree,@Lengths[0],LiteralCount);
  BuildTree(aDistanceTree,@Lengths[LiteralCount],DistanceCount);

 end;

 // Decodes the symbols of a compressed block up to its end code
 procedure InflateBlockData(const aLengthTree,aDistanceTree:TPasLLMInflateTree);
 var Symbol,Distance:TPasLLMUInt32;
     Length,Offset,Index:TPasLLMSizeInt;
 begin
  repeat
   Symbol:=DecodeSymbol(aLengthTree);
   if Symbol<256 then begin

    // Literal
    EnsureOutput(1);
    aDestData[DestCount]:=Symbol;
    inc(DestCount);

   end else if Symbol=256 then begin

    // End of the block
    break;

   end else begin

    // Length and distance of a copy, both within the alphabet and the copy within the output so far
    dec(Symbol,257);
    if Symbol>28 then begin
     RaiseError;
    end;
    Length:=ReadBits(LengthBits[Symbol],LengthBase[Symbol]);
    Distance:=DecodeSymbol(aDistanceTree);
    if Distance>29 then begin
     RaiseError;
    end;
    Offset:=ReadBits(DistanceBits[Distance],DistanceBase[Distance]);
    if Offset>DestCount then begin
     RaiseError;
    end;

    // The copy may overlap its own output, so it goes byte by byte
    EnsureOutput(Length);
    for Index:=0 to Length-1 do begin
     aDestData[DestCount+Index]:=aDestData[(DestCount+Index)-Offset];
    end;
    inc(DestCount,Length);

   end;
  until false;
 end;

 // Copies a stored block, which starts at the next byte boundary
 procedure InflateUncompressedBlock;
 var Length,InverseLength:TPasLLMUInt32;
 begin

  // The rest of the current byte is padding
  BitCount:=0;
  if (SourceEnd-SourcePosition)<4 then begin
   RaiseError;
  end;
  Length:=(TPasLLMUInt32(Input^[SourcePosition+1]) shl 8) or Input^[SourcePosition];
  InverseLength:=(TPasLLMUInt32(Input^[SourcePosition+3]) shl 8) or Input^[SourcePosition+2];
  if Length<>((not InverseLength) and $ffff) then begin
   RaiseError;
  end;
  inc(SourcePosition,4);

  // The data, which has to be complete
  if (SourceEnd-SourcePosition)<TPasLLMSizeInt(Length) then begin
   RaiseError;
  end;
  if Length>0 then begin
   EnsureOutput(Length);
   Move(Input^[SourcePosition],aDestData[DestCount],Length);
   inc(SourcePosition,Length);
   inc(DestCount,Length);
  end;

 end;

 // Decodes all blocks up to the final one
 procedure Uncompress;
 var Final:boolean;
     BlockType:TPasLLMUInt32;
 begin
  BitCount:=0;
  repeat
   Final:=GetBit<>0;
   BlockType:=ReadBits(2,0);
   case BlockType of
    0:begin
     InflateUncompressedBlock;
    end;
    1:begin
     InflateBlockData(FixedSymbolLengthTree,FixedDistanceTree);
    end;
    2:begin
     DecodeTrees(SymbolLengthTree,DistanceTree);
     InflateBlockData(SymbolLengthTree,DistanceTree);
    end;
    else begin
     RaiseError;
    end;
   end;
  until Final;
 end;

var CompressionMethodAndFlags,Flags:TPasLLMUInt32;
    CheckSum:TPasLLMUInt32;
begin

 result:=false;
 aDestData:=nil;
 if (aInSize<=0) or (not assigned(aInData)) then begin
  exit;
 end;

 // The fixed codes and the tables of the length and distance codes
 BuildFixedTrees(FixedSymbolLengthTree,FixedDistanceTree);
 BuildBitsBase(LengthBits,LengthBase,4,3);
 BuildBitsBase(DistanceBits,DistanceBase,2,1);
 LengthBits[28]:=0;
 LengthBase[28]:=258;

 Input:=aInData;
 SourcePosition:=0;
 SourceEnd:=aInSize;
 DestCount:=0;
 Tag:=0;
 BitCount:=0;
 if aInSize<(high(TPasLLMSizeInt) div 8) then begin
  SetLength(aDestData,(aInSize*4)+64);
 end else begin
  SetLength(aDestData,aInSize);
 end;
 try

  if aParseHeader then begin

   // zlib header: deflate with a window of at most 32 KiB, no preset dictionary, valid check bits; the Adler-32
   // checksum follows the deflate stream on the next byte, and whatever comes after it is ignored
   if aInSize<6 then begin
    RaiseError;
   end;
   CompressionMethodAndFlags:=Input^[0];
   Flags:=Input^[1];
   if ((((((CompressionMethodAndFlags shl 8)+Flags) mod 31)<>0) or
        ((CompressionMethodAndFlags and $f)<>8)) or
       ((CompressionMethodAndFlags shr 4)>7)) or
      ((Flags and $20)<>0) then begin
    RaiseError;
   end;
   SourcePosition:=2;
   SourceEnd:=aInSize-4;
   Uncompress;
   CheckSum:=(((TPasLLMUInt32(Input^[SourcePosition]) shl 24) or (TPasLLMUInt32(Input^[SourcePosition+1]) shl 16)) or
              (TPasLLMUInt32(Input^[SourcePosition+2]) shl 8)) or Input^[SourcePosition+3];
   if Adler32(@aDestData[0],DestCount)<>CheckSum then begin
    RaiseError;
   end;

  end else begin

   // A raw stream ends with its final block
   Uncompress;

  end;

  SetLength(aDestData,DestCount);
  result:=true;

 except
  on EPasLLMInflate do begin
   aDestData:=nil;
   result:=false;
  end;
 end;

end;
{$endif}

{$ifndef PasLLMDeflateZLib}
initialization
 InitializeLookUpTables;
{$endif}
end.
